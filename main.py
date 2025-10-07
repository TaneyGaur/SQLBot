import asyncio
import os
import pickle
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import aiomysql
from openai import AsyncOpenAI
import faiss
import numpy as np
from langsmith import traceable
from langsmith.wrappers import wrap_openai
import hashlib
import json
import logging
import tiktoken
from collections import defaultdict
from datetime import timedelta
import uuid
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import DESCENDING
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("sql_chatbot.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# Initialize tiktoken encoders
try:
    embedding_encoder = tiktoken.get_encoding("cl100k_base")
    llm_encoder = tiktoken.encoding_for_model("gpt-4o-mini")
    logger.info("✓ Tiktoken encoders initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize tiktoken encoders: {e}")
    embedding_encoder = None
    llm_encoder = None

# FastAPI app
app = FastAPI()


# Pydantic models
class QueryRequest(BaseModel):
    query: str


class FeedbackRequest(BaseModel):
    query: str
    sql: str
    is_success: bool


class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: datetime = None
    results: Optional[List[Dict[str, Any]]] = None
    query: Optional[str] = None

    def __init__(self, **data):
        if data.get("timestamp") is None:
            data["timestamp"] = datetime.now()
        super().__init__(**data)


class QueryRequestWithSession(BaseModel):
    query: str
    session_id: Optional[str] = None


# Constants
VECTOR_STORE_PATH = "vector_store"
FAISS_INDEX_FILE = f"{VECTOR_STORE_PATH}/faiss.index"
METADATA_FILE = f"{VECTOR_STORE_PATH}/metadata.pkl"
SCHEMA_CACHE_FILE = f"{VECTOR_STORE_PATH}/schema_cache.json"

# Pricing constants
PRICING = {
    "gpt-4o-mini": {"input": 0.150 / 1_000_000, "output": 0.600 / 1_000_000},
    "text-embedding-3-small": {"input": 0.020 / 1_000_000},
}


def count_tokens(text: str, model_type: str = "llm") -> int:
    """Count tokens using tiktoken"""
    if model_type == "embedding" and embedding_encoder:
        return len(embedding_encoder.encode(text))
    elif model_type == "llm" and llm_encoder:
        return len(llm_encoder.encode(text))
    else:
        return len(text.split()) * 1.3


def count_messages_tokens(messages: List[Dict[str, str]]) -> int:
    """Count tokens for chat completion messages"""
    if not llm_encoder:
        return sum(len(msg.get("content", "").split()) * 1.3 for msg in messages)

    tokens = 0
    for message in messages:
        tokens += 4
        tokens += len(llm_encoder.encode(message.get("content", "")))
        tokens += len(llm_encoder.encode(message.get("role", "")))
    tokens += 2
    return tokens


class TokenTracker:
    """Track token usage and costs with tiktoken"""

    def __init__(self):
        self.total_embedding_tokens = 0
        self.total_llm_input_tokens = 0
        self.total_llm_output_tokens = 0
        self.total_cost = 0.0
        self.query_count = 0

    def add_embedding_tokens(self, tokens: int) -> float:
        """Add embedding tokens and return cost"""
        self.total_embedding_tokens += tokens
        cost = tokens * PRICING["text-embedding-3-small"]["input"]
        self.total_cost += cost
        return cost

    def add_llm_tokens(self, input_tokens: int, output_tokens: int) -> float:
        """Add LLM tokens and return cost"""
        self.total_llm_input_tokens += input_tokens
        self.total_llm_output_tokens += output_tokens

        input_cost = input_tokens * PRICING["gpt-4o-mini"]["input"]
        output_cost = output_tokens * PRICING["gpt-4o-mini"]["output"]
        total_cost = input_cost + output_cost

        self.total_cost += total_cost
        return total_cost

    def increment_query_count(self):
        """Increment the query counter"""
        self.query_count += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics"""
        return {
            "embedding_tokens": self.total_embedding_tokens,
            "llm_input_tokens": self.total_llm_input_tokens,
            "llm_output_tokens": self.total_llm_output_tokens,
            "total_tokens": self.total_embedding_tokens
            + self.total_llm_input_tokens
            + self.total_llm_output_tokens,
            "total_cost": round(self.total_cost, 6),
            "total_queries": self.query_count,
            "avg_cost_per_query": (
                round(self.total_cost / self.query_count, 6)
                if self.query_count > 0
                else 0
            ),
        }


class MongoDBChatMemory:
    """Manage chat history per session using MongoDB"""

    def __init__(self, mongo_client: AsyncIOMotorClient, db_name: str = "sql_chatbot"):
        self.client = mongo_client
        self.db = self.client[db_name]
        self.sessions_collection = self.db["chat_sessions"]
        self.messages_collection = self.db["chat_messages"]
        self._message_buffers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._batch_size = 2  # Flush after each user-assistant pair

        logger.info("MongoDB Chat Memory initialized")

    async def create_indexes(self):
        """Create indexes for better query performance"""
        try:
            await self.sessions_collection.create_index("session_id", unique=True)
            await self.sessions_collection.create_index([("last_active", DESCENDING)])
            await self.messages_collection.create_index("session_id")
            await self.messages_collection.create_index(
                [("session_id", 1), ("timestamp", 1)]
            )
            logger.info("✓ MongoDB indexes created")
        except Exception as e:
            logger.error(f"Error creating indexes: {e}")

    async def create_session(self) -> str:
        """Create a new session in MongoDB"""
        session_id = str(uuid.uuid4())
        session_doc = {
            "session_id": session_id,
            "created_at": datetime.now(),
            "last_active": datetime.now(),
            "message_count": 0,
        }

        try:
            await self.sessions_collection.insert_one(session_doc)
            logger.info(f"Created new session in MongoDB: {session_id}")
            return session_id
        except Exception as e:
            logger.error(f"Error creating session: {e}")
            raise

    async def get_recent_sessions(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Get the most recent sessions from MongoDB"""
        try:
            sessions = (
                await self.sessions_collection.find()
                .sort("last_active", DESCENDING)
                .limit(limit)
                .to_list(length=limit)
            )

            result = []
            for session in sessions:
                # Get first user message as preview
                first_message = await self.messages_collection.find_one(
                    {"session_id": session["session_id"], "role": "user"},
                    sort=[("timestamp", 1)],
                )

                preview = "New chat"
                if first_message:
                    content = first_message.get("content", "")
                    preview = content[:50] + "..." if len(content) > 50 else content

                result.append(
                    {
                        "session_id": session["session_id"],
                        "last_active": session["last_active"].isoformat(),
                        "message_count": session.get("message_count", 0),
                        "preview": preview,
                    }
                )

            return result
        except Exception as e:
            logger.error(f"Error fetching recent sessions: {e}")
            return []

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        results: Optional[List[Dict[str, Any]]] = None,
        query: Optional[str] = None,
    ) -> None:
        """Buffer a message and flush if batch is ready"""
        message_doc = {
            "session_id": session_id,
            "role": role,
            "content": content,
            "timestamp": datetime.now(),
            "results": results,
            "query": query,
        }

        self._message_buffers[session_id].append(message_doc)

        # Update session metadata immediately
        await self.sessions_collection.update_one(
            {"session_id": session_id},
            {"$set": {"last_active": datetime.now()}, "$inc": {"message_count": 1}},
        )

        logger.debug(f"Session {session_id}: Buffered {role} message to MongoDB")

        # Flush if batch ready or after assistant message
        if (
            len(self._message_buffers[session_id]) >= self._batch_size
            or role == "assistant"
        ):
            await self._flush_buffer(session_id)

    async def _flush_buffer(self, session_id: str) -> None:
        """Flush buffered messages for a session"""
        if not self._message_buffers[session_id]:
            return

        try:
            buffered_msgs = self._message_buffers[session_id][:]
            await self.messages_collection.insert_many(buffered_msgs)
            logger.debug(
                f"Session {session_id}: Flushed {len(buffered_msgs)} messages to MongoDB"
            )
            self._message_buffers[session_id].clear()
        except Exception as e:
            logger.error(f"Error flushing buffer for {session_id}: {e}")
            # Note: Buffered messages remain for potential retry on next add

    async def get_history(
        self, session_id: str, limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Get chat history for a session from MongoDB"""
        await self._flush_buffer(session_id)  # Ensure latest messages are saved
        try:
            messages = (
                await self.messages_collection.find({"session_id": session_id})
                .sort("timestamp", 1)
                .limit(limit)
                .to_list(length=limit)
            )

            return [
                {
                    "role": msg["role"],
                    "content": msg["content"],
                    "timestamp": msg["timestamp"].isoformat(),
                    "results": msg.get("results"),
                    "query": msg.get("query"),
                }
                for msg in messages
            ]
        except Exception as e:
            logger.error(f"Error fetching history: {e}")
            return []

    async def get_context_summary(
        self, session_id: str, max_context_pairs: int = 3
    ) -> str:
        """Get a concise summary of recent conversation context"""
        history = await self.get_history(session_id, limit=max_context_pairs * 2)
        if not history:
            return ""

        context = "Recent conversation:\n"
        for msg in history[-(max_context_pairs * 2) :]:
            role_label = "User Query" if msg["role"] == "user" else "Generated SQL"
            content = (
                msg["content"][:100] if len(msg["content"]) > 100 else msg["content"]
            )
            if len(msg["content"]) > 100:
                content += "..."
            context += f"- {role_label}: {content}\n"

        return context

    async def clear_session(self, session_id: str) -> None:
        """Clear a specific session from MongoDB"""
        await self._flush_buffer(session_id)  # Flush any pending messages
        try:
            await self.messages_collection.delete_many({"session_id": session_id})
            await self.sessions_collection.delete_one({"session_id": session_id})
            logger.info(f"Cleared session from MongoDB: {session_id}")
        except Exception as e:
            logger.error(f"Error clearing session: {e}")
            raise

    async def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics from MongoDB"""
        try:
            total_sessions = await self.sessions_collection.count_documents({})
            total_messages = await self.messages_collection.count_documents({})

            return {"active_sessions": total_sessions, "total_messages": total_messages}
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {"active_sessions": 0, "total_messages": 0}


# Global instances
chat_memory: Optional[MongoDBChatMemory] = None
token_tracker = TokenTracker()


# Environment Loader
def load_env() -> Dict[str, Any]:
    load_dotenv()
    return {
        "db_host": os.getenv("DB_HOST"),
        "db_port": int(os.getenv("DB_PORT", 3306)),
        "db_name": os.getenv("DB_NAME"),
        "db_user": os.getenv("DB_USER"),
        "db_password": os.getenv("DB_PASSWORD"),
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "langsmith_api_key": os.getenv("LANGSMITH_API_KEY"),
        "langsmith_project": os.getenv("LANGSMITH_PROJECT", "SQL-Chatbot"),
        "mongodb_uri": os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        "mongodb_db_name": os.getenv("MONGODB_DB_NAME", "sql_chatbot"),
    }


# Database Connection
async def create_pool(env: Dict[str, Any]) -> aiomysql.Pool:
    print(
        f"Connecting to DB: host={env['db_host']}, port={env['db_port']}, db={env['db_name']}, user={env['db_user']}"
    )
    return await aiomysql.create_pool(
        host=env["db_host"],
        port=env["db_port"],
        db=env["db_name"],
        user=env["db_user"],
        password=env["db_password"],
        autocommit=True,
        minsize=2,
        maxsize=10,
        pool_recycle=3600,
    )


async def execute_query(pool: aiomysql.Pool, sql: str) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        async with conn.cursor(aiomysql.DictCursor) as cur:
            await cur.execute(sql)
            return await cur.fetchall()


# Schema caching
def get_schema_cache_key(db_name: str, host: str, port: int) -> str:
    """Generate a unique cache key for the database schema"""
    return hashlib.md5(f"{host}:{port}:{db_name}".encode()).hexdigest()


async def get_schema(
    pool: aiomysql.Pool, db_name: str, host: str, port: int, force_refresh: bool = False
) -> str:
    """Get schema with persistent caching, excluding certain columns"""
    cache_key = get_schema_cache_key(db_name, host, port)

    if not force_refresh and os.path.exists(SCHEMA_CACHE_FILE):
        try:
            with open(SCHEMA_CACHE_FILE, "r") as f:
                cache_data = json.load(f)
                if cache_data.get("cache_key") == cache_key:
                    print("✓ Schema loaded from cache")
                    return cache_data["schema"]
        except Exception as e:
            print(f"Warning: Could not load schema cache: {e}")

    print("Fetching schema from database...")
    tables = [
        "applicant",
        "employee",
        "employeeApplicants",
        "inventory",
        "location",
        "paymentLedger",
        "plan",
        "project",
    ]
    tables_placeholder = ", ".join(["%s"] * len(tables))

    # Specify columns to exclude per table
    exclude_columns = {"inventory": ["totalcost"], "applicant": ["projectname"]}

    # Fetch columns (excluding specific columns)
    columns_sql = f"""
    SELECT table_name, column_name, data_type
    FROM information_schema.columns
    WHERE table_schema = %s 
      AND table_name IN ({tables_placeholder})
      AND (
        (table_name != 'inventory' OR column_name NOT IN ('totalcost'))
        AND
        (table_name != 'applicant' OR column_name NOT IN ('projectname'))
      )
    ORDER BY table_name, ordinal_position;
    """

    # Fetch primary keys
    pk_sql = f"""
    SELECT table_name, column_name
    FROM information_schema.key_column_usage
    WHERE constraint_name = 'PRIMARY' AND table_schema = %s AND table_name IN ({tables_placeholder})
    ORDER BY table_name;
    """

    # Fetch foreign keys
    fk_sql = f"""
    SELECT 
        tc.table_name, 
        kcu.column_name, 
        kcu.referenced_table_name,
        kcu.referenced_column_name
    FROM 
        information_schema.table_constraints AS tc 
        JOIN information_schema.key_column_usage AS kcu
        ON tc.constraint_name = kcu.constraint_name
        AND tc.table_schema = kcu.table_schema
    WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema = %s AND tc.table_name IN ({tables_placeholder})
    ORDER BY tc.table_name;
    """

    async with pool.acquire() as conn:
        async with conn.cursor(aiomysql.DictCursor) as cur:
            # Fetch columns
            await cur.execute(columns_sql, (db_name, *tables))
            columns_rows = await cur.fetchall()
            # Fetch PKs
            await cur.execute(pk_sql, (db_name, *tables))
            pk_rows = await cur.fetchall()
            # Fetch FKs
            await cur.execute(fk_sql, (db_name, *tables))
            fk_rows = await cur.fetchall()

    schema: Dict[str, Dict[str, Any]] = {}
    for row in columns_rows:
        table = row["table_name"]
        if table not in schema:
            schema[table] = {"columns": [], "pk": [], "fk": {}}
        schema[table]["columns"].append(f"{row['column_name']} ({row['data_type']})")

    for row in pk_rows:
        table = row["table_name"]
        if table in schema:
            schema[table]["pk"].append(row["column_name"])

    for row in fk_rows:
        table = row["table_name"]
        col = row["column_name"]
        ref_table = row["referenced_table_name"]
        ref_col = row["referenced_column_name"]
        if table in schema:
            schema[table]["fk"][col] = f"{ref_table}.{ref_col}"

    schema_lines = []
    for table, data in schema.items():
        schema_lines.append(f"Table {table}:")
        schema_lines.append(f"Columns: {', '.join(data['columns'])}")
        if data["pk"]:
            schema_lines.append(f"Primary Key: {', '.join(data['pk'])}")
        if data["fk"]:
            fk_str = ", ".join([f"{col} -> {ref}" for col, ref in data["fk"].items()])
            schema_lines.append(f"Foreign Keys: {fk_str}")
        schema_lines.append("")  # Empty line for separation

    schema_str = "\n".join(schema_lines).strip()

    try:
        os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
        with open(SCHEMA_CACHE_FILE, "w") as f:
            json.dump({"cache_key": cache_key, "schema": schema_str}, f)
        print("✓ Schema cached successfully")
    except Exception as e:
        print(f"Warning: Could not save schema cache: {e}")

    return schema_str


# LLM Interaction
@traceable(run_type="embedding", tags=["embedding", "openai"])
async def generate_embedding(
    client: AsyncOpenAI, text: str
) -> Tuple[List[float], int, float]:
    """Generate embedding and return embedding, tokens used, and cost"""
    start_time = time.time()

    estimated_tokens = count_tokens(text, model_type="embedding")

    response = await client.embeddings.create(
        input=text, model="text-embedding-3-small"
    )
    elapsed_time = time.time() - start_time

    actual_tokens = response.usage.total_tokens
    cost = token_tracker.add_embedding_tokens(actual_tokens)

    if estimated_tokens != actual_tokens:
        logger.debug(f"Token estimation: {estimated_tokens} vs actual: {actual_tokens}")

    logger.info(f"Embedding: {actual_tokens} tokens, ${cost:.6f}, {elapsed_time:.2f}s")

    return response.data[0].embedding, actual_tokens, cost


@traceable(run_type="llm", tags=["sql-generation", "openai"])
async def generate_sql(client: AsyncOpenAI, prompt: str) -> Tuple[str, int, int, float]:
    """Generate SQL and return SQL, input tokens, output tokens, and cost"""
    start_time = time.time()

    system_message = {
        "role": "system",
        "content": """You are a SQL expert that generates accurate and safe SQL queries for MySQL based on the provided schema and user query.

CRITICAL RULES:
1. Strictly use table and column names exactly as they appear in the schema
2. PRIORITIZE patterns from successful queries (marked as ✓ SUCCESS)
3. COMPLETELY AVOID patterns from failed queries (marked as ✗ FAILED)
4. For developer role queries, use the 'Role' table and 'roleId' column unless the schema explicitly indicates otherwise
5. Do not use LIKE for exact name matches unless specified
6. Return ONLY the raw SQL query - no explanations, no markdown, no prefixes like "Generated SQL:", no code blocks
7. Consider the conversation context - if user refers to "them", "those", "that table" etc., use context from previous messages
8. Your response must be ONLY executable SQL that can be run directly


IMPORTANT: Your entire response must be valid SQL syntax. Do not include ANY other text before or after the SQL query.

When you see failed query patterns, actively avoid similar SQL structures and approaches.
When you see successful query patterns, use them as templates for similar requests.
Use conversation history to understand references and follow-up questions.""",
    }

    messages = [system_message, {"role": "user", "content": prompt}]

    estimated_input_tokens = count_messages_tokens(messages)

    response = await client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, temperature=0.1
    )
    elapsed_time = time.time() - start_time

    actual_input_tokens = response.usage.prompt_tokens
    actual_output_tokens = response.usage.completion_tokens

    cost = token_tracker.add_llm_tokens(actual_input_tokens, actual_output_tokens)

    if abs(estimated_input_tokens - actual_input_tokens) > 5:
        logger.debug(
            f"Input token estimation: {estimated_input_tokens} vs actual: {actual_input_tokens}"
        )

    logger.info(
        f"SQL Generation: {actual_input_tokens} input + {actual_output_tokens} output tokens, ${cost:.6f}, {elapsed_time:.2f}s"
    )

    sql = response.choices[0].message.content.strip()

    # Aggressive cleaning to ensure only SQL is returned
    sql = sql.replace("```sql", "").replace("```", "").strip()

    # Remove common prefixes if present
    prefixes_to_remove = [
        "Generated SQL:",
        "SQL:",
        "Query:",
        "Here is the SQL:",
        "The SQL query is:",
        "SQL Query:",
    ]
    for prefix in prefixes_to_remove:
        if sql.upper().startswith(prefix.upper()):
            sql = sql[len(prefix) :].strip()

    # Ensure we only have the SQL statement
    if ";" in sql and sql.count(";") == 1:
        sql = sql.split(";")[0].strip() + ";"
    elif not sql.endswith(";"):
        sql += ";"

    return sql, actual_input_tokens, actual_output_tokens, cost


# Persistent Vector Store
class PersistentVectorStore:
    def __init__(self, dim: int = 1536):
        self.dim = dim
        self.queries: List[Tuple[str, str, bool]] = []
        self.latest_success: Optional[Tuple[str, str]] = None

        os.makedirs(VECTOR_STORE_PATH, exist_ok=True)

        if os.path.exists(FAISS_INDEX_FILE) and os.path.exists(METADATA_FILE):
            self.load()
        else:
            self.index = faiss.IndexFlatIP(dim)
            print("✓ Created new FAISS index")

    def save(self) -> None:
        """Persist the vector store to disk"""
        try:
            faiss.write_index(self.index, FAISS_INDEX_FILE)
            with open(METADATA_FILE, "wb") as f:
                pickle.dump(
                    {"queries": self.queries, "latest_success": self.latest_success}, f
                )
            print(f"✓ Vector store saved ({len(self.queries)} entries)")
        except Exception as e:
            print(f"Error saving vector store: {e}")

    def load(self) -> None:
        """Load the vector store from disk"""
        try:
            self.index = faiss.read_index(FAISS_INDEX_FILE)
            with open(METADATA_FILE, "rb") as f:
                data = pickle.load(f)
                self.queries = data["queries"]
                self.latest_success = data.get("latest_success")
            print(f"✓ Vector store loaded ({len(self.queries)} entries)")
        except Exception as e:
            print(f"Error loading vector store: {e}")
            self.index = faiss.IndexFlatIP(self.dim)
            self.queries = []
            self.latest_success = None

    def add(
        self, embedding: List[float], user_query: str, sql_query: str, is_success: bool
    ) -> None:
        """Add a new query-SQL pair with success status"""
        emb_np = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(emb_np)
        self.index.add(emb_np)
        self.queries.append((user_query, sql_query, is_success))

        if is_success:
            self.latest_success = (user_query, sql_query)

        self.save()

    def search(
        self,
        embedding: List[float],
        k: int = 3,
        success_threshold: float = 0.75,
        failure_threshold: float = 0.95,
    ) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        """Search for similar queries and return successful and failed examples"""
        if self.index.ntotal == 0:
            return [], []

        emb_np = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(emb_np)

        scores, indices = self.index.search(emb_np, min(k * 2, self.index.ntotal))

        success_results = []
        failed_results = []

        if self.latest_success:
            success_results.append(self.latest_success)

        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.queries):
                query, sql, is_success = self.queries[idx]

                if is_success and score >= success_threshold:
                    if (query, sql) not in success_results:
                        success_results.append((query, sql))
                        if len(success_results) >= k:
                            break
                elif not is_success and score >= failure_threshold:
                    if (query, sql) not in failed_results:
                        failed_results.append((query, sql))

        return success_results[:k], failed_results[:k]

    def get_stats(self) -> Dict[str, int]:
        """Get statistics about the vector store"""
        total = len(self.queries)
        successful = sum(1 for _, _, success in self.queries if success)
        failed = total - successful
        return {"total": total, "successful": successful, "failed": failed}


# Global state
env = load_env()
pool: Optional[aiomysql.Pool] = None
vector_store: Optional[PersistentVectorStore] = None
client: Optional[AsyncOpenAI] = None
schema: Optional[str] = None
mongo_client: Optional[AsyncIOMotorClient] = None


# Startup event
@app.on_event("startup")
async def startup_event():
    global pool, client, schema, vector_store, mongo_client, chat_memory

    os.environ["LANGSMITH_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "true")
    os.environ["LANGSMITH_API_KEY"] = env["langsmith_api_key"]
    os.environ["LANGCHAIN_PROJECT"] = env["langsmith_project"]

    client = wrap_openai(AsyncOpenAI(api_key=env["openai_api_key"]))
    pool = await create_pool(env)
    schema = await get_schema(pool, env["db_name"], env["db_host"], env["db_port"])
    print(f"✓ Database Schema loaded:\n{schema[:200]}...\n")

    # Initialize MongoDB
    try:
        mongo_client = AsyncIOMotorClient(env["mongodb_uri"])
        chat_memory = MongoDBChatMemory(mongo_client, env["mongodb_db_name"])
        await chat_memory.create_indexes()
        print("✓ MongoDB connected and chat memory initialized")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        raise

    vector_store = PersistentVectorStore()
    stats = vector_store.get_stats()
    print(
        f"✓ Vector store initialized: {stats['successful']} successful, {stats['failed']} failed queries"
    )


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    if pool:
        pool.close()
        await pool.wait_closed()
        print("✓ Database pool closed")
    if vector_store:
        vector_store.save()
        print("✓ Vector store saved")
    if chat_memory:
        for sid in list(chat_memory._message_buffers.keys()):
            await chat_memory._flush_buffer(sid)
        print("✓ All buffered messages flushed to MongoDB")
    if mongo_client:
        mongo_client.close()
        print("✓ MongoDB connection closed")


# Frontend - Same HTML as before, no changes needed
@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    # [HTML content remains exactly the same as in your original code]
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CAASAA SQL Assistant</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        :root {
            --bg-main: #0a0a0a;
            --bg-secondary: #111111;
            --bg-chat: #0f0f0f;
            --user-bubble: #2a2a2a;
            --bot-bubble: #1a1a1a;
            --text-primary: #ffffff;
            --text-secondary: #e5e5e5;
            --text-muted: #888888;
            --peach: #ff9f7a;
            --peach-light: #ffb399;
            --gradient-text: linear-gradient(135deg, #ff9f7a 0%, #ffb399 25%, #e8b4ff 50%, #c4b5fd 75%, #a78bfa 100%);
            --border: rgba(255, 255, 255, 0.05);
            --input-bg: #1a1a1a;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-main);
            background-image: 
                linear-gradient(rgba(255, 255, 255, 0.01) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 255, 255, 0.01) 1px, transparent 1px);
            background-size: 20px 20px;
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .app-container {
            width: 100%;
            max-width: 1400px;
            height: 90vh;
            display: flex;
            gap: 0;
            overflow: hidden;
        }

        .sidebar {
            width: 280px;
            background: var(--bg-secondary);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            border-radius: 24px 0 0 24px;
            transition: transform 0.3s ease;
        }

        .sidebar.hidden {
            transform: translateX(-120%);
            position: absolute;
        }

        .sidebar-header {
            padding: 20px;
            border-bottom: 1px solid var(--border);
        }

        .new-chat-btn {
            width: 100%;
            
            color: var(--bg-main);
            border: none;
            border-radius: 12px;
            padding: 12px 16px;
            font-size: 0.875rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
        }

        .new-chat-btn:hover {
            background: var(--peach-light);
            transform: translateY(-1px);
        }

        .sessions-list {
            flex: 1;
            overflow-y: auto;
            padding: 12px;
        }

        .sessions-list::-webkit-scrollbar {
            width: 4px;
        }

        .sessions-list::-webkit-scrollbar-track {
            background: transparent;
        }

        .sessions-list::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 2px;
        }

        .session-item {
            background: var(--bg-chat);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 8px;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .session-item:hover {
            background: var(--bg-main);
            border-color: var(--peach);
        }

        .session-item.active {
            background: var(--bg-main);
            border-color: var(--peach);
        }

        .session-preview {
            color: var(--text-secondary);
            font-size: 0.8rem;
            margin-bottom: 6px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        .session-meta {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.7rem;
            color: var(--text-muted);
        }

        .main-content {
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            background: var(--bg-chat);
            border-radius: 0 24px 24px 0;
            border: 1px solid var(--border);
            border-left: none;
        }

        .main-content.full-width {
            border-radius: 24px;
            border-left: 1px solid var(--border);
        }

        .header {
            background: var(--bg-secondary);
            padding: 40px;
            text-align: center;
            border-bottom: 1px solid var(--border);
            position: relative;
        }

        .toggle-sidebar-btn {
            position: absolute;
            left: 20px;
            top: 50%;
            transform: translateY(-50%);
            background: var(--bg-chat);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 8px 12px;
            color: var(--text-primary);
            cursor: pointer;
            font-size: 1.2rem;
            transition: all 0.2s ease;
        }

        .toggle-sidebar-btn:hover {
            background: var(--bg-main);
            border-color: var(--peach);
        }

        .header h1 {
            font-size: 2.5rem;
            font-weight: 400;
            background: var(--gradient-text);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 12px;
            letter-spacing: -0.02em;
        }

        .header p {
            color: var(--text-muted);
            font-size: 0.95rem;
            font-weight: 300;
        }

        .chat-area {
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        .messages {
            flex: 1;
            padding: 32px;
            overflow-y: auto;
            scroll-behavior: smooth;
        }

        .messages::-webkit-scrollbar {
            width: 4px;
        }

        .messages::-webkit-scrollbar-track {
            background: transparent;
        }

        .messages::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 2px;
        }

        .message-wrapper {
            display: flex;
            margin-bottom: 28px;
            animation: messageSlide 0.4s ease-out;
        }

        @keyframes messageSlide {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .message-wrapper.user {
            justify-content: flex-end;
        }

        .message-wrapper.bot {
            justify-content: flex-start;
        }

        .message-content {
            display: flex;
            align-items: flex-start;
            max-width: 75%;
            gap: 14px;
        }

        .user .message-content {
            flex-direction: row-reverse;
        }

        .avatar {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 600;
            font-size: 0.95rem;
            flex-shrink: 0;
        }

        .user-avatar {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }

        .bot-avatar {
            background: var(--bg-secondary);
            color: var(--text-primary);
            border: 2px solid var(--border);
        }

        .message-bubble {
            padding: 16px 20px;
            border-radius: 20px;
            font-size: 0.925rem;
            line-height: 1.6;
            word-wrap: break-word;
        }

        .user .message-bubble {
            background: var(--user-bubble);
            color: var(--text-secondary);
            border-bottom-right-radius: 6px;
            border: 1px solid var(--border);
        }

        .bot .message-bubble {
            background: var(--bot-bubble);
            color: var(--text-secondary);
            border-bottom-left-radius: 6px;
            border: 1px solid var(--border);
        }

        .sql-code {
            background: var(--bg-main);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
            margin: 12px 0;
            font-family: 'SF Mono', Monaco, monospace;
            font-size: 0.85rem;
            color: #7dd3fc;
            white-space: pre-wrap;
            overflow-x: auto;
        }

        .results-table {
            margin: 12px 0;
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
            background: var(--bg-main);
            max-height: 300px;
            overflow-y: auto;
        }

        .results-table table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
        }

        .results-table th {
            background: var(--bg-secondary);
            color: var(--text-primary);
            padding: 12px 16px;
            text-align: left;
            font-weight: 600;
            font-size: 0.8rem;
            border-bottom: 1px solid var(--border);
        }

        .results-table td {
            padding: 10px 16px;
            border-bottom: 1px solid var(--border);
            color: var(--text-secondary);
        }

        .error-message {
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.2);
            color: #fca5a5;
            padding: 12px 16px;
            border-radius: 10px;
            margin: 12px 0;
            font-size: 0.85rem;
        }

        .input-container {
            padding: 24px 32px;
            background: var(--bg-secondary);
            border-top: 1px solid var(--border);
        }

        .input-wrapper {
            display: flex;
            align-items: flex-end;
            gap: 12px;
            background: var(--input-bg);
            border-radius: 24px;
            padding: 4px;
            border: 1px solid var(--border);
        }

        #queryInput {
            flex: 1;
            background: transparent;
            border: none;
            padding: 14px 20px;
            color: var(--text-primary);
            font-size: 0.925rem;
            font-family: inherit;
            resize: none;
            min-height: 24px;
            max-height: 120px;
            outline: none;
        }

        #queryInput::placeholder {
            color: var(--text-muted);
        }

        .send-button {
            
            color: var(--bg-main);
            border: none;
            border-radius: 20px;
            padding: 12px 20px;
            font-size: 0.85rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            min-width: 80px;
        }

        .send-button:hover:not(:disabled) {
            background: var(--peach-light);
            transform: translateY(-1px);
        }

        .send-button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        .feedback-buttons {
            margin-top: 12px;
            display: flex;
            gap: 10px;
        }

        .feedback-btn {
            background: transparent;
            border: 1px solid var(--border);
            color: var(--text-muted);
            border-radius: 16px;
            padding: 6px 14px;
            font-size: 0.75rem;
            cursor: pointer;
            transition: all 0.3s ease;
        }

        .feedback-btn:hover {
            border-color: var(--peach);
            color: var(--peach);
        }

        .loading-indicator {
            display: flex;
            align-items: center;
            gap: 10px;
            color: var(--text-muted);
            font-size: 0.85rem;
        }

        .spinner {
            width: 16px;
            height: 16px;
            border: 2px solid var(--border);
            border-top: 2px solid var(--peach);
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .intro-message {
            background: rgba(255, 159, 122, 0.05);
            border: 1px solid rgba(255, 159, 122, 0.1);
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 24px;
            color: var(--text-secondary);
            font-size: 0.875rem;
            line-height: 1.6;
        }

        @media (max-width: 768px) {
            .app-container {
                max-width: 100%;
                height: 100vh;
            }

            .sidebar {
                position: fixed;
                left: 0;
                top: 0;
                bottom: 0;
                z-index: 999;
                border-radius: 0;
            }

            .sidebar.hidden {
                transform: translateX(-100%);
            }

            .main-content {
                width: 100%;
                border-radius: 0;
            }
        }
    </style>
</head>
<body>
    <div class="app-container">
        <div class="sidebar hidden" id="sidebar">
            <div class="sidebar-header">
                <button class="new-chat-btn" onclick="startNewChat()">
                    <span>✨</span> New Chat
                </button>
            </div>
            <div class="sessions-list" id="sessionsList">
                <div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 0.85rem;">
                    Loading chat history...
                </div>
            </div>
        </div>

        <div class="main-content full-width" id="mainContent">
            <div class="header">
                <button class="toggle-sidebar-btn" onclick="toggleSidebar()">☰</button>
                <h1>CAASAA SQL Assistant</h1>
                <p>Ask questions in natural language and get SQL results instantly</p>
            </div>

            <div class="chat-area">
                <div class="messages" id="messages">
                    <div class="intro-message">
                        <strong>💡 Getting Started:</strong> Ask questions like "Show all users", "Find developers", "Count active projects", etc. I'll convert your questions to SQL queries and show you the results.
                    </div>
                </div>

                <div class="input-container">
                    <div class="input-wrapper">
                        <textarea 
                            id="queryInput" 
                            placeholder="Ask a question about your database..."
                            rows="1"
                        ></textarea>
                        <button class="send-button" id="sendBtn" onclick="sendQuery()">
                            Send
                        </button>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let isProcessing = false;
        let currentSessionId = null;
        let sidebarVisible = false;

        window.addEventListener('load', () => {
            loadRecentSessions();
        });

        function toggleSidebar() {
            const sidebar = document.getElementById('sidebar');
            const mainContent = document.getElementById('mainContent');
            
            sidebarVisible = !sidebarVisible;
            
            if (sidebarVisible) {
                sidebar.classList.remove('hidden');
                mainContent.classList.remove('full-width');
            } else {
                sidebar.classList.add('hidden');
                mainContent.classList.add('full-width');
            }
        }
        
        async function loadRecentSessions() {
            try {
                const response = await fetch('/sessions/recent');
                const data = await response.json();
                
                const sessionsList = document.getElementById('sessionsList');
                
                if (data.sessions.length === 0) {
                    sessionsList.innerHTML = '<div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 0.85rem;">No chat history yet</div>';
                    return;
                }
                
                sessionsList.innerHTML = data.sessions.map(session => `
                    <div class="session-item ${session.session_id === currentSessionId ? 'active' : ''}" 
                         onclick="loadSession('${session.session_id}')">
                        <div class="session-preview">${escapeHtml(session.preview)}</div>
                        <div class="session-meta">
                            <span>${session.message_count} messages</span>
                            <span>${formatTimeAgo(session.last_active)}</span>
                        </div>
                    </div>
                `).join('');
            } catch (error) {
                console.error('Error loading sessions:', error);
                document.getElementById('sessionsList').innerHTML = 
                    '<div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 0.85rem;">Failed to load chat history</div>';
            }
        }
        
        async function loadSession(sessionId) {
            try {
                const response = await fetch(`/session/${sessionId}/history`);
                const data = await response.json();
                
                currentSessionId = sessionId;
                
                const messagesContainer = document.getElementById('messages');
                messagesContainer.innerHTML = '';
                
                data.history.forEach(msg => {
                    if (msg.role === 'user') {
                        addMessage(escapeHtml(msg.content), true);
                    } else {
                        let content = '<strong>Generated SQL:</strong><div class="sql-code">' + escapeHtml(msg.content) + '</div>';
                        
                        if (msg.results) {
                            content += '<strong>Results:</strong>' + formatResults(msg.results);
                        }
                        
                        const messageId = `message-${Date.now()}-${Math.random()}`;
                        addMessage(content, false, messageId);
                        
                        if (msg.content) {
                            addFeedbackButtons(messageId, msg.query || '', msg.content);
                        }
                    }
                });
                
                loadRecentSessions();
                
            } catch (error) {
                console.error('Error loading session:', error);
                alert('Failed to load chat history');
            }
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        function formatTimeAgo(isoString) {
            const date = new Date(isoString);
            const now = new Date();
            const diffMs = now - date;
            const diffMins = Math.floor(diffMs / 60000);
            
            if (diffMins < 1) return 'Just now';
            if (diffMins < 60) return `${diffMins}m ago`;
            
            const diffHours = Math.floor(diffMins / 60);
            if (diffHours < 24) return `${diffHours}h ago`;
            
            const diffDays = Math.floor(diffHours / 24);
            if (diffDays < 7) return `${diffDays}d ago`;
            
            return date.toLocaleDateString();
        }

        document.getElementById('queryInput').addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = Math.min(this.scrollHeight, 120) + 'px';
        });

        document.getElementById('queryInput').addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendQuery();
            }
        });

        function addMessage(content, isUser = false, messageId = null) {
            const messagesContainer = document.getElementById('messages');
            
            const messageWrapper = document.createElement('div');
            messageWrapper.className = `message-wrapper ${isUser ? 'user' : 'bot'}`;
            if (messageId) messageWrapper.id = messageId;

            const messageContent = document.createElement('div');
            messageContent.className = 'message-content';

            const avatar = document.createElement('div');
            avatar.className = `avatar ${isUser ? 'user-avatar' : 'bot-avatar'}`;
            avatar.textContent = isUser ? 'U' : '🤖';

            const messageBubble = document.createElement('div');
            messageBubble.className = 'message-bubble';
            messageBubble.innerHTML = content;

            messageContent.appendChild(avatar);
            const bubbleContainer = document.createElement('div');
            bubbleContainer.appendChild(messageBubble);
            messageContent.appendChild(bubbleContainer);

            messageWrapper.appendChild(messageContent);
            messagesContainer.appendChild(messageWrapper);
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
            
            return messageWrapper;
        }

        function addLoadingMessage() {
            const loadingContent = `
                <div class="loading-indicator">
                    <div class="spinner"></div>
                    Processing your query...
                </div>
            `;
            return addMessage(loadingContent, false, 'loading-message');
        }

        function removeLoadingMessage() {
            const loadingMessage = document.getElementById('loading-message');
            if (loadingMessage) {
                loadingMessage.remove();
            }
        }

        function formatResults(results) {
            if (!results || results.length === 0) {
                return '<div class="error-message">No results found</div>';
            }
            
            const headers = Object.keys(results[0]);
            let tableHtml = '<div class="results-table"><table><thead><tr>';
            
            headers.forEach(header => {
                tableHtml += `<th>${escapeHtml(header)}</th>`;
            });
            tableHtml += '</tr></thead><tbody>';
            
            results.forEach(row => {
                tableHtml += '<tr>';
                headers.forEach(header => {
                    const value = row[header] !== null && row[header] !== undefined ? row[header] : '';
                    tableHtml += `<td>${escapeHtml(String(value))}</td>`;
                });
                tableHtml += '</tr>';
            });
            
            tableHtml += '</tbody></table></div>';
            return tableHtml;
        }

        function addFeedbackButtons(messageId, query, sql) {
            const messageWrapper = document.getElementById(messageId);
            if (!messageWrapper) return;
            
            const feedbackDiv = document.createElement('div');
            feedbackDiv.className = 'feedback-buttons';
            feedbackDiv.innerHTML = `
                <button class="feedback-btn" onclick="sendFeedback('${messageId}', '${encodeURIComponent(query)}', '${encodeURIComponent(sql)}', true)">
                    ✓ Correct
                </button>
                <button class="feedback-btn" onclick="sendFeedback('${messageId}', '${encodeURIComponent(query)}', '${encodeURIComponent(sql)}', false)">
                    ✗ Incorrect
                </button>
            `;
            
            const bubble = messageWrapper.querySelector('.message-bubble');
            if (bubble) {
                bubble.appendChild(feedbackDiv);
            }
        }

        async function sendFeedback(messageId, encodedQuery, encodedSql, isSuccess) {
            const query = decodeURIComponent(encodedQuery);
            const sql = decodeURIComponent(encodedSql);
            
            try {
                const response = await fetch('/feedback', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query, sql, is_success: isSuccess })
                });
                
                if (!response.ok) throw new Error('Failed to send feedback');
                
                const feedbackButtons = document.querySelector(`#${messageId} .feedback-buttons`);
                if (feedbackButtons) {
                    feedbackButtons.innerHTML = `
                        <span style="color: ${isSuccess ? '#10b981' : '#ef4444'}; font-size: 0.75rem;">
                            ${isSuccess ? '✓ Marked as correct' : '✗ Marked as incorrect'}
                        </span>
                    `;
                }
            } catch (error) {
                console.error('Error sending feedback:', error);
                alert('Failed to send feedback');
            }
        }

        async function sendQuery() {
            if (isProcessing) return;
            
            const queryInput = document.getElementById('queryInput');
            const sendBtn = document.getElementById('sendBtn');
            const query = queryInput.value.trim();
            
            if (!query) return;
            
            addMessage(escapeHtml(query), true);
            queryInput.value = '';
            queryInput.style.height = 'auto';
            
            isProcessing = true;
            sendBtn.disabled = true;
            sendBtn.textContent = 'Sending...';
            
            const loadingMessage = addLoadingMessage();
            
            try {
                const response = await fetch('/query', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        query: query,
                        session_id: currentSessionId
                    })
                });
                
                if (!response.ok) throw new Error('Failed to process query');
                
                const data = await response.json();
                
                if (!currentSessionId) {
                    currentSessionId = data.session_id;
                    console.log('Session created:', currentSessionId);
                }
                
                removeLoadingMessage();
                
                const content = `
                    <strong>Generated SQL:</strong>
                    <div class="sql-code">${escapeHtml(data.sql)}</div>
                    <strong>Results:</strong>
                    ${formatResults(data.results)}
                `;
                
                const messageId = `message-${Date.now()}`;
                addMessage(content, false, messageId);
                addFeedbackButtons(messageId, query, data.sql);
                
                loadRecentSessions();
                
            } catch (error) {
                removeLoadingMessage();
                const errorContent = `
                    <div class="error-message">
                        <strong>Error:</strong> ${escapeHtml(error.message)}
                    </div>
                `;
                addMessage(errorContent);
            } finally {
                isProcessing = false;
                sendBtn.disabled = false;
                sendBtn.textContent = 'Send →';
            }
        }

        function startNewChat() {
            currentSessionId = null;
            document.getElementById('messages').innerHTML = `
                <div class="intro-message">
                    <strong>💡 Getting Started:</strong> Ask questions like "Show all users", "Find developers", "Count active projects", etc. I'll convert your questions to SQL queries and show you the results.
                </div>
            `;
            
            document.querySelectorAll('.session-item').forEach(item => {
                item.classList.remove('active');
            });
            
            console.log('Started new chat session');
        }
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)


# Query endpoint - Updated to store results in MongoDB
@app.post("/query")
@traceable(name="process_query", run_type="chain", tags=["query-processing"])
async def process_query(request: QueryRequestWithSession):
    query_start_time = time.time()
    query_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    session_id = request.session_id
    if not session_id:
        session_id = await chat_memory.create_session()
        logger.info(f"[Query {query_id}] New session created: {session_id}")
    else:
        logger.info(f"[Query {query_id}] Using existing session: {session_id}")

    logger.info(f"[Query {query_id}] Starting: '{request.query}'")

    # Add user message to MongoDB
    await chat_memory.add_message(session_id, "user", request.query)

    # Increment query counter
    token_tracker.increment_query_count()

    try:
        # Generate SQL query with session context
        sql_gen_start = time.time()
        sql, embedding, query_metrics = await orchesteration(
            client, vector_store, schema, request.query, session_id
        )
        sql_gen_time = time.time() - sql_gen_start

        # Execute query
        db_exec_start = time.time()
        results = await execute_query(pool, sql)
        db_exec_time = time.time() - db_exec_start

        # Auto-detect success for feedback
        is_success = len(results) > 0 and not (
            any("count" in key.lower() for key in results[0].keys())
            and all(
                results[0][key] == 0
                for key in results[0].keys()
                if "count" in key.lower()
            )
        )

        vector_store.add(embedding, request.query, sql, is_success)

        # Store SQL and results in MongoDB
        await chat_memory.add_message(
            session_id, "assistant", sql, results=results, query=request.query
        )

        # Calculate total time
        total_time = time.time() - query_start_time

        # Get cumulative stats
        cumulative_stats = token_tracker.get_stats()

        # Log complete query metrics
        logger.info(f"[Query {query_id}] Completed Successfully")
        logger.info(f"[Query {query_id}] Session: {session_id}")
        logger.info(f"[Query {query_id}] SQL: {sql}")
        logger.info(f"[Query {query_id}] Results: {len(results)} rows")
        logger.info(f"[Query {query_id}] Timing Breakdown:")
        logger.info(f"  - SQL Generation: {sql_gen_time:.2f}s")
        logger.info(f"  - DB Execution: {db_exec_time:.2f}s")
        logger.info(f"  - Total Time: {total_time:.2f}s")
        logger.info(f"[Query {query_id}] Token Usage (This Query):")
        logger.info(f"  - Embedding: {query_metrics['embedding_tokens']} tokens")
        logger.info(f"  - LLM Input: {query_metrics['llm_input_tokens']} tokens")
        logger.info(f"  - LLM Output: {query_metrics['llm_output_tokens']} tokens")
        logger.info(f"  - Total Tokens: {query_metrics['total_tokens']} tokens")
        logger.info(f"[Query {query_id}] Cost: ${query_metrics['total_cost']:.6f}")
        logger.info(f"[Query {query_id}] Cumulative Stats:")
        logger.info(f"  - Total Queries: {cumulative_stats['total_queries']}")
        logger.info(f"  - Total Tokens Used: {cumulative_stats['total_tokens']}")
        logger.info(f"  - Total Cost: ${cumulative_stats['total_cost']:.6f}")
        logger.info(
            f"  - Avg Cost/Query: ${cumulative_stats['avg_cost_per_query']:.6f}"
        )
        logger.info(f"[Query {query_id}] Success: {is_success}")
        logger.info("-" * 80)

        return {
            "session_id": session_id,
            "sql": sql,
            "results": results,
            "metrics": {
                "total_time": round(total_time, 2),
                "sql_generation_time": round(sql_gen_time, 2),
                "db_execution_time": round(db_exec_time, 2),
                "tokens": query_metrics,
                "success": is_success,
                "cumulative_stats": cumulative_stats,
            },
        }
    except Exception as e:
        total_time = time.time() - query_start_time
        logger.error(f"[Query {query_id}] Failed after {total_time:.2f}s: {str(e)}")

        if "embedding" in locals() and "sql" in locals():
            vector_store.add(embedding, request.query, sql, False)

        await chat_memory.add_message(session_id, "assistant", f"Error: {str(e)}")

        raise HTTPException(status_code=500, detail=str(e))


# Feedback endpoint
@app.post("/feedback")
@traceable(run_type="chain", tags=["feedback-processing"])
async def process_feedback(request: FeedbackRequest):
    try:
        embedding, tokens, cost = await generate_embedding(client, request.query)
        vector_store.add(embedding, request.query, request.sql, request.is_success)

        logger.info(
            f"Feedback recorded: '{request.query}' -> {'SUCCESS' if request.is_success else 'FAILED'}"
        )

        return {"status": "Feedback recorded successfully"}
    except Exception as e:
        logger.error(f"Feedback error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# SQL Generator
@traceable(
    name="orchesteration",
    run_type="chain",
    tags=["sql-query-generation", "orchestration"],
)
async def orchesteration(
    client: AsyncOpenAI,
    vector_store: PersistentVectorStore,
    schema: str,
    user_query: str,
    session_id: Optional[str] = None,
) -> Tuple[str, List[float], Dict[str, Any]]:
    """Generate SQL query with context from similar successful/failed queries and chat history"""

    # Generate embedding for the user query
    embedding, embed_tokens, embed_cost = await generate_embedding(client, user_query)

    # Search for similar queries
    similar_success, similar_failed = vector_store.search(embedding, k=3)

    # Build context for the LLM
    context = ""

    # Use context summary from MongoDB
    if session_id:
        conversation_context = await chat_memory.get_context_summary(
            session_id, max_context_pairs=2
        )
        if conversation_context:
            context += f"{conversation_context}\n"

    if similar_success:
        context += "✓ SUCCESS - Use these patterns as reference:\n"
        for i, (q, s) in enumerate(similar_success, 1):
            context += f"{i}. User Query: '{q}'\n   SQL: {s}\n\n"
        context += "\n"

    if similar_failed:
        context += "✗ FAILED - AVOID these patterns completely:\n"
        for i, (q, s) in enumerate(similar_failed, 1):
            context += f"{i}. User Query: '{q}'\n   Incorrect SQL: {s}\n\n"
        context += "Do NOT use similar approaches to the failed queries above.\n\n"

    # Construct the prompt
    prompt = f"""{context}Database Schema:
{schema}

User Request: {user_query}

Generate a MySQL query for this request. Follow successful patterns and avoid failed patterns."""

    sql, llm_input_tokens, llm_output_tokens, llm_cost = await generate_sql(
        client, prompt
    )

    # Compile metrics
    metrics = {
        "embedding_tokens": embed_tokens,
        "llm_input_tokens": llm_input_tokens,
        "llm_output_tokens": llm_output_tokens,
        "total_tokens": embed_tokens + llm_input_tokens + llm_output_tokens,
        "total_cost": round(embed_cost + llm_cost, 6),
    }

    return sql, embedding, metrics


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint with system stats"""
    stats = vector_store.get_stats() if vector_store else {}
    token_stats = token_tracker.get_stats()
    memory_stats = await chat_memory.get_stats()

    return {
        "status": "healthy",
        "database_connected": pool is not None,
        "mongodb_connected": mongo_client is not None,
        "schema_loaded": schema is not None,
        "vector_store_stats": stats,
        "token_usage": token_stats,
        "chat_memory": memory_stats,
    }


# Admin endpoint to view vector store stats
@app.get("/admin/stats")
async def get_stats():
    """Get detailed statistics about the vector store"""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")

    stats = vector_store.get_stats()
    token_stats = token_tracker.get_stats()

    return {
        "vector_store": {
            "total_queries": stats["total"],
            "successful_queries": stats["successful"],
            "failed_queries": stats["failed"],
            "success_rate": (
                f"{(stats['successful'] / stats['total'] * 100):.1f}%"
                if stats["total"] > 0
                else "0%"
            ),
            "latest_success": (
                vector_store.latest_success[0] if vector_store.latest_success else None
            ),
        },
        "token_usage": {
            "total_embedding_tokens": token_stats["embedding_tokens"],
            "total_llm_input_tokens": token_stats["llm_input_tokens"],
            "total_llm_output_tokens": token_stats["llm_output_tokens"],
            "total_tokens": token_stats["total_tokens"],
            "total_cost_usd": token_stats["total_cost"],
            "average_cost_per_query": (
                round(token_stats["total_cost"] / stats["total"], 6)
                if stats["total"] > 0
                else 0
            ),
        },
    }


# Admin endpoint to clear vector store
@app.post("/admin/clear")
async def clear_vector_store():
    """Clear the vector store (use with caution)"""
    global vector_store
    vector_store = PersistentVectorStore()
    return {"status": "Vector store cleared"}


# Session management endpoints - Updated for MongoDB
@app.post("/session/create")
async def create_session():
    """Create a new chat session in MongoDB"""
    session_id = await chat_memory.create_session()
    return {"session_id": session_id}


@app.get("/session/{session_id}/history")
async def get_session_history(session_id: str):
    """Get chat history for a session from MongoDB"""
    history = await chat_memory.get_history(session_id)
    return {"session_id": session_id, "message_count": len(history), "history": history}


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear a specific session from MongoDB"""
    await chat_memory.clear_session(session_id)
    return {"status": "session cleared", "session_id": session_id}


@app.get("/session/stats")
async def get_memory_stats():
    """Get chat memory statistics from MongoDB"""
    return await chat_memory.get_stats()


@app.get("/sessions/recent")
async def get_recent_sessions():
    """Get list of recent chat sessions from MongoDB"""
    sessions = await chat_memory.get_recent_sessions(limit=5)
    return {"sessions": sessions, "count": len(sessions)}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))  # Render sets PORT dynamically
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info")
