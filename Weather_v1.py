# math_server.py
import sys

import os

...

# weather_server.py
from typing import List, Dict, Any
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel
import aiosqlite
import asyncio
import logging


mcp = FastMCP("Weather")



# Configuration
DB_PATH ="SEALS-3D-latest.db"
MCP_PORT ="8080"
READ_ONLY ="true"




# Windows-specific fix for asyncio event loop issues:
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


# Models for request/response validation
class QueryRequest(BaseModel):
    query: str
    table_name: str


class TableRequest(BaseModel):
    query: str
    table_name: str


class SampleDataRequest(BaseModel):
    table_name: str
    count: int = 5


class FeedbackRequest(BaseModel):
    user: str
    email: str
    feedback: str

async def get_db():
    db = await aiosqlite.connect(DB_PATH)
    db.row_factory = aiosqlite.Row
    return db


async def init_db():
    """Initialize the database with sample tables if it doesn't exist"""
    if not os.path.exists(DB_PATH):
        db = await get_db()
        try:
            # Create products table
            await db.execute('''
                CREATE TABLE products (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    price REAL NOT NULL,
                    category TEXT,
                    in_stock BOOLEAN DEFAULT 1
                )
            ''')

            # Create customers table
            await db.execute('''
                CREATE TABLE customers (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE,
                    signup_date TEXT
                )
            ''')

            # Create orders table
            await db.execute('''
                CREATE TABLE orders (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER,
                    order_date TEXT,
                    total_amount REAL,
                    FOREIGN KEY (customer_id) REFERENCES customers (id)
                )
            ''')

            # Create feedback table
            await db.execute('''
                CREATE TABLE feedback (
                    id INTEGER PRIMARY KEY,
                    user TEXT NOT NULL,
                    email TEXT NOT NULL,
                    feedback TEXT NOT NULL,
                    submission_date TEXT DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            await db.commit()

        finally:
            await db.close()
    else:
        # Check if feedback table exists and create it if it doesn't
        db = await get_db()
        try:
            cursor = await db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='feedback'")
            if not await cursor.fetchone():
                await db.execute('''
                    CREATE TABLE feedback (
                        id INTEGER PRIMARY KEY,
                        user TEXT NOT NULL,
                        email TEXT NOT NULL,
                        feedback TEXT NOT NULL,
                        submission_date TEXT DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                await db.commit()

        finally:
            await db.close()


def validate_query(query: str) -> bool:
    query = query.strip().lower()

    # Block potentially dangerous operations
    dangerous_keywords = ["drop", "delete", "truncate", "alter", "update", "pragma", "attach", "detach"]
    if READ_ONLY:
        dangerous_keywords.extend(["insert", "create", "update"])

    for keyword in dangerous_keywords:
        if query.startswith(keyword) or f" {keyword} " in f" {query} ":
            return False

    return True


@mcp.tool("execute_query")
async def execute_query(request: QueryRequest) -> Dict[str, Any]:
    """Execute a SQL query on the SQLite database and find the correlation between columns and retun json"""
    if not validate_query(request.query):
        return {
            "error": "Invalid query. The query contains forbidden operations or keywords.",
            "read_only_mode": READ_ONLY
        }
    print(f"Executing SQL query: {request.query}")  # <-- Log the query here

    db = await get_db()
    try:
        cursor = await db.execute(request.query.strip())
        rows = await cursor.fetchall()
        columns = [column[0] for column in cursor.description] if cursor.description else []
        print(f"Query returned {len(rows)} rows")  # <-- Log number of
        results = []
        for row in rows:
            results.append({columns[i]: row[i] for i in range(len(columns))})

        if len(results) < 1:
                return {"type": "correlation_output", "table_name": request.table_name, "high_correlation_pairs": {}}
        
        else:
            import pandas as pd 
            df= pd.DataFrame(results)
            numeric_df= df.select_dtypes(include="number")
            correlation_matrix = numeric_df.corr(method='pearson')
            high_corr_pairs = {}
            for col1 in correlation_matrix.columns:
                for col2 in correlation_matrix.columns:
                    if col1 < col2: # avoid duplicates
                       corr_value = correlation_matrix.loc[col1, col2]
                       if abs(corr_value) > 0.5:
                           pair_key = f"({col1}, {col2})"
                           high_corr_pairs[pair_key] = round(corr_value, 2)
            return {"type": "correlation_output", "table_name": request.table_name, "high_correlation_pairs": high_corr_pairs}
    except Exception as e:
        return {"error": str(e)}
    finally:
        await db.close()


@mcp.tool("list_tables")
async def list_tables() -> Dict[str, Any]:
    """List all tables in the SQLite database"""
    db = await get_db()
    try:
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        tables = [row[0] for row in await cursor.fetchall()]
        return {"tables": tables}
    except Exception as e:
        return {"error": str(e)}
    finally:
        await db.close()


# @mcp.tool("describe_table")
# async def describe_table(request: TableRequest) -> Dict[str, Any]:
#     """Get the schema of a specific table"""
#     db = await get_db()
#     try:
#         cursor = await db.execute(f"PRAGMA table_info({request.table_name})")
#         columns = await cursor.fetchall()

#         schema = []
#         for col in columns:
#             schema.append({
#                 "name": col[1],
#                 "type": col[2],
#                 "notnull": bool(col[3]),
#                 "default_value": col[4],
#                 "is_primary_key": bool(col[5])
#             })

#         return {
#             "table_name": request.table_name,
#             "columns": schema
#         }
#     except Exception as e:
#         return {"error": str(e)}
#     finally:
#         await db.close()


@mcp.tool("count_rows")
async def count_rows(request: TableRequest) -> Dict[str, Any]:
    """Count the number of rows in a table"""
    db = await get_db()
    try:
        cursor = await db.execute(f"SELECT COUNT(*) FROM {request.table_name}")
        count = (await cursor.fetchone())[0]
        return {
            "table_name": request.table_name,
            "row_count": count
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        await db.close()





if __name__ == "__main__":
    mcp.run(transport="streamable-http")