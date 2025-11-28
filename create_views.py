#!/usr/bin/env python3
"""Create lowercase compatibility views for Northwind database."""

import sqlite3
import sys
from pathlib import Path

def create_views(db_path: str = "data/northwind.sqlite"):
    """Create lowercase compatibility views."""
    db_file = Path(db_path)
    if not db_file.exists():
        print(f"Error: Database not found at {db_path}")
        print("Run: curl -L -o data/northwind.sqlite https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db")
        return False
    
    try:
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        # Create lowercase views
        views_sql = """
        CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;
        CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details";
        CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;
        CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;
        CREATE VIEW IF NOT EXISTS categories AS SELECT * FROM Categories;
        CREATE VIEW IF NOT EXISTS suppliers AS SELECT * FROM Suppliers;
        """
        
        cursor.executescript(views_sql)
        conn.commit()
        conn.close()
        
        print("Lowercase compatibility views created successfully")
        return True
    except Exception as e:
        print(f"Error creating views: {e}")
        return False

if __name__ == "__main__":
    db_path = sys.argv[1] if len(sys.argv) > 1 else "data/northwind.sqlite"
    create_views(db_path)

