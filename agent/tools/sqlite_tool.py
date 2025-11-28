"""SQLite database access and schema introspection tool."""

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
import re


@dataclass
class QueryResult:
    """Result of a SQL query execution."""
    success: bool
    columns: List[str]
    rows: List[Tuple]
    error: Optional[str] = None
    row_count: int = 0


class SQLiteTool:
    """Tool for SQLite database access and schema introspection."""
    
    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")
        self._schema_cache: Optional[Dict[str, List[Dict]]] = None
        self._ensure_lowercase_views()
    
    def get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        return sqlite3.connect(str(self.db_path))
    
    def _ensure_lowercase_views(self) -> None:
        """Create lowercase compatibility views if they do not exist."""
        view_statements = [
            'CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;',
            'CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details";',
            'CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;',
            'CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;',
            'CREATE VIEW IF NOT EXISTS categories AS SELECT * FROM Categories;',
            'CREATE VIEW IF NOT EXISTS suppliers AS SELECT * FROM Suppliers;'
        ]
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                for stmt in view_statements:
                    cursor.execute(stmt)
                conn.commit()
        except Exception:
            # Views are an optional convenience; failures here shouldn't block execution.
            pass
    
    def get_schema(self, refresh: bool = False) -> Dict[str, List[Dict]]:
        """Get database schema with table names and columns using PRAGMA."""
        if self._schema_cache and not refresh:
            return self._schema_cache
        
        schema = {}
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Get all tables using sqlite_master
            cursor.execute("""
                SELECT name FROM sqlite_master 
                WHERE type='table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name
            """)
            tables = [row[0] for row in cursor.fetchall()]
            
            # Use PRAGMA table_info for each table to get column information
            for table in tables:
                cursor.execute(f'PRAGMA table_info("{table}")')
                columns = []
                for row in cursor.fetchall():
                    columns.append({
                        'cid': row[0],
                        'name': row[1],
                        'type': row[2],
                        'notnull': row[3],
                        'default': row[4],
                        'pk': row[5]
                    })
                schema[table] = columns
        
        self._schema_cache = schema
        return schema
    
    def get_schema_string(self) -> str:
        """Get a formatted string representation of the schema."""
        schema = self.get_schema()
        lines = ["DATABASE SCHEMA:"]
        for table, columns in schema.items():
            col_defs = ", ".join([f"{c['name']} {c['type']}" for c in columns])
            lines.append(f"  {table}({col_defs})")
        return "\n".join(lines)
    
    def get_tables_used(self, sql: str) -> List[str]:
        """Extract table names used in a SQL query."""
        schema = self.get_schema()
        tables_used = []
        sql_upper = sql.upper()
        
        for table in schema.keys():
            # Check for table name in query (case-insensitive)
            pattern = rf'\b{re.escape(table)}\b'
            if re.search(pattern, sql, re.IGNORECASE):
                tables_used.append(table)
            # Also check for quoted table names
            if f'"{table}"' in sql:
                tables_used.append(table)
        
        return list(set(tables_used))
    
    def execute_query(self, sql: str) -> QueryResult:
        """Execute a SQL query and return results."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql)
                
                # Get column names
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                
                # Fetch all rows
                rows = cursor.fetchall()
                
                return QueryResult(
                    success=True,
                    columns=columns,
                    rows=rows,
                    row_count=len(rows)
                )
        except Exception as e:
            return QueryResult(
                success=False,
                columns=[],
                rows=[],
                error=str(e)
            )
    
    def validate_sql(self, sql: str) -> Tuple[bool, Optional[str]]:
        """Validate SQL syntax without executing."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                # Use EXPLAIN to validate without executing
                cursor.execute(f"EXPLAIN {sql}")
                return True, None
        except Exception as e:
            return False, str(e)


# Singleton instance
_tool_instance: Optional[SQLiteTool] = None


def get_sqlite_tool(db_path: str = "data/northwind.sqlite") -> SQLiteTool:
    """Get or create the SQLite tool singleton."""
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = SQLiteTool(db_path)
    return _tool_instance
