"""
DSPy Signatures and Modules for the Retail Analytics Copilot.

This module provides DSPy signatures for defining structured input/output interfaces
and corresponding modules that implement multi-step reasoning pipelines for the
retail analytics system. It supports three main processing routes:
- RAG: Retrieval-Augmented Generation for document-based queries
- SQL: SQL generation for database queries
- Hybrid: Combined approach using both SQL and RAG

Key Features:
- Type-safe signatures with clear input/output specifications
- Intelligent routing based on question characteristics
- SQL generation and repair capabilities
- Multi-stage reasoning with explanations and confidence scores
"""

import dspy
from typing import List, Optional, Literal
import json
import re
import os
import sys


# ============================================
# DSPy Signatures
# ============================================

class RouterSignature(dspy.Signature):
    """
    Classify a question into the appropriate processing route.
    
    Routing Rules:
    - 'rag': Use when question asks about policies, definitions, rules, or procedures
             that can be answered from documents alone. Examples: "What is the return policy?",
             "According to the product policy, what is...", "What does KPI X mean?"
    
    - 'sql': Use when question requires data aggregation, calculations, or queries
             that need database access. No document context needed. Examples: "Top 3 products by revenue",
             "Total sales in 1997", "Average order value"
    
    - 'hybrid': Use when question needs BOTH document context (definitions, KPIs, calendar dates)
                AND database queries. Examples: "Using the AOV definition, what was AOV in Winter 1997?",
                "During Summer Beverages 1997 as defined in marketing calendar, which category...",
                "Per the KPI definition of gross margin, who was the top customer..."
    
    Key indicators:
    - "as defined in", "using the", "per the", "from the marketing calendar" → likely hybrid
    - "top", "total", "sum", "revenue", "average" without doc references → likely sql
    - "policy", "definition", "what is" without data queries → likely rag
    """
    
    question: str = dspy.InputField(desc="The user's analytics question")
    format_hint: str = dspy.InputField(desc="Expected output format (e.g., 'int', 'float', 'list[...]')")
    
    route: str = dspy.OutputField(desc="One of: 'rag', 'sql', 'hybrid'")
    reasoning: str = dspy.OutputField(desc="Brief explanation (1-2 sentences) for the routing decision")


class PlannerSignature(dspy.Signature):
    """
    Extract constraints and parameters from a question using retrieved context.
    
    This signature guides the LM to identify key constraints and parameters that
    will be needed for SQL generation, such as:
    - Time ranges (start/end dates)
    - Product categories or entities
    - KPI definitions to apply
    - Specific business rules mentioned in context
    
    Helps normalize the question into structured parameters.
    """
    
    question: str = dspy.InputField(desc="The user's analytics question")
    retrieved_context: str = dspy.InputField(desc="Retrieved document chunks (catalog, KPI docs, policies, etc.)")
    
    date_start: str = dspy.OutputField(desc="Start date if applicable (YYYY-MM-DD format), or 'none'")
    date_end: str = dspy.OutputField(desc="End date if applicable (YYYY-MM-DD format), or 'none'")
    categories: str = dspy.OutputField(desc="Comma-separated list of relevant categories, or 'none'")
    kpi_formula: str = dspy.OutputField(desc="KPI formula to use if applicable, or 'none'")
    entities: str = dspy.OutputField(desc="Key entities mentioned (products, customers, etc.), or 'none'")


class NLToSQLSignature(dspy.Signature):
    """
    Generate a SQLite query from natural language question.
    
    IMPORTANT SQLite Syntax Rules:
    - Use strftime('%Y', date_column) for year extraction, NOT YEAR() or EXTRACT()
    - Use strftime('%m', date_column) for month extraction, NOT MONTH() or EXTRACT()
    - Use strftime('%Y-%m-%d', date_column) for date formatting
    - Use CAST(value AS REAL) or CAST(value AS INTEGER) for type conversion
    - Table and column names with spaces must be quoted: "Table Name"
    - Use proper JOIN syntax: INNER JOIN, LEFT JOIN, etc.
    - Aggregate functions: SUM(), COUNT(), AVG(), MAX(), MIN()
    - Use ROUND(value, 2) for rounding to 2 decimals
    - Spell function names correctly: strftime (NOT strftfiles, strftInstance, strfttime)
    - Spell keywords correctly: BETWEEN (NOT BETWEDIR, BETWEN)
    - Complete date ranges: BETWEEN '1997-12-01' AND '1997-12-31' (NOT BETWEEN '1997-12' AND '%d')
    - Use proper table aliases: If you reference p.CategoryID, you must have "Products p" in FROM/JOIN
    - Check table names in schema: Use exact table names from schema (may be Order_Details not OrderDetails)
    
    PREFERRED JOIN PATTERNS (Northwind database):
    - Revenue queries: JOIN Orders o ON ... JOIN "Order Details" od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID
    - Category queries: JOIN Products p ON ... JOIN Categories c ON p.CategoryID = c.CategoryID
    - Revenue formula: SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) from "Order Details"
    - Cost of Goods: If no CostOfGoods field exists, assume CostOfGoods ≈ 0.7 * UnitPrice
    - You can use lowercase views: orders, order_items, products, customers, categories (if available)
    
    The generated SQL should be:
    - Valid SQLite syntax (NOT PostgreSQL, MySQL, or other databases)
    - Executable without modification
    - Use actual table and column names from the schema
    - Properly handle NULL values and data types
    - All table aliases must be defined in FROM/JOIN clauses
    - Complete and valid - no placeholders, no incomplete expressions
    
    Do NOT use:
    - EXTRACT() function (use strftime instead)
    - YEAR(), MONTH() functions (use strftime instead)
    - Generic placeholders like "table1", "column1", "AGGREGATE_FUNCTION"
    - Quotes around SQL keywords like "SELECT" or "FROM"
    - Typos: strftfiles, strftInstance, BETWEDIR, etc.
    - Incomplete expressions: '%d', missing table aliases, incomplete date ranges
    """
    
    question: str = dspy.InputField(desc="The user's analytics question")
    schema: str = dspy.InputField(desc="Database schema (table names, columns, types)")
    constraints: str = dspy.InputField(desc="Extracted constraints (dates, categories, KPIs)")
    format_hint: str = dspy.InputField(desc="Expected output format (e.g., 'int', 'list[{product:str, revenue:float}]')")
    
    sql: str = dspy.OutputField(desc="Valid SQLite query ONLY. No markdown, no quotes around keywords, use actual table/column names from schema")
    explanation: str = dspy.OutputField(desc="Brief explanation of the query logic (2-3 sentences)")


class SQLRepairSignature(dspy.Signature):
    """
    Repair a failed SQLite query based on error message.
    
    When SQL execution fails, this signature guides the LM to:
    - Analyze the error message
    - Identify syntax or logic issues
    - Generate a corrected SQLite-compatible version
    
    Common SQLite-specific fixes:
    - Replace EXTRACT(YEAR FROM date) with strftime('%Y', date)
    - Replace YEAR(date) with strftime('%Y', date)
    - Replace MONTH(date) with strftime('%m', date)
    - Fix table/column name quoting issues
    - Remove quotes around SQL keywords
    - Fix JOIN syntax errors
    - Correct aggregate function usage
    
    The repaired SQL must be valid SQLite syntax.
    """
    
    original_sql: str = dspy.InputField(desc="The SQL query that failed")
    error_message: str = dspy.InputField(desc="The error message from execution")
    schema: str = dspy.InputField(desc="Database schema for reference")
    question: str = dspy.InputField(desc="Original question to provide context")
    
    repaired_sql: str = dspy.OutputField(desc="Fixed SQLite query ONLY. No markdown, no quotes around keywords, use SQLite syntax")
    fix_explanation: str = dspy.OutputField(desc="What was fixed and why")


class SynthesizerSignature(dspy.Signature):
    """
    Synthesize a final answer from SQL results and context.
    
    This signature guides the LM to:
    - Interpret SQL query results in business context
    - Incorporate information from retrieved documents
    - Format the answer according to format_hint specifications
    - Provide confidence score based on data quality
    
    Ensures the final answer matches the expected format and includes
    proper context from supporting documents.
    """
    
    question: str = dspy.InputField(desc="The user's analytics question")
    format_hint: str = dspy.InputField(desc="Expected output format (e.g., 'int', 'float', '{category:str, quantity:int}')")
    sql_result: str = dspy.InputField(desc="Result from SQL execution (columns and rows)")
    retrieved_context: str = dspy.InputField(desc="Relevant document chunks for context and validation")
    
    final_answer: str = dspy.OutputField(desc="Answer matching the exact format_hint specification")
    explanation: str = dspy.OutputField(desc="1-2 sentence explanation of how the answer was derived")
    confidence: float = dspy.OutputField(desc="Confidence score 0.0-1.0 based on data quality and clarity")


class RAGAnswerSignature(dspy.Signature):
    """
    Answer a question using only retrieved document context.
    
    This signature is used when questions are best answered by RAG alone,
    typically for:
    - Policy questions
    - Definitions and KPI explanations
    - Historical information from documents
    - Rule-based queries
    
    No SQL execution is involved; answers come directly from documents.
    """
    
    question: str = dspy.InputField(desc="The user's question")
    format_hint: str = dspy.InputField(desc="Expected output format")
    retrieved_context: str = dspy.InputField(desc="Retrieved document chunks (most relevant first)")
    
    answer: str = dspy.OutputField(desc="Answer matching the format_hint")
    explanation: str = dspy.OutputField(desc="Brief explanation with source document reference")


# ============================================
# DSPy Modules
# ============================================

class RouterModule(dspy.Module):
    """
    Routes questions to the appropriate processing pipeline.
    
    Uses chain-of-thought reasoning to determine if a question should be
    handled via RAG, SQL, or a hybrid approach. Includes fallback logic
    for invalid route outputs from the LM.
    """
    
    def __init__(self):
        super().__init__()
        self.router = dspy.ChainOfThought(RouterSignature)
    
    def forward(self, question: str, format_hint: str) -> dspy.Prediction:
        """
        Route a question to the appropriate handler.
        
        Args:
            question: The user's analytics question
            format_hint: Expected output format specification
        
        Returns:
            Prediction with 'route' ('rag', 'sql', 'hybrid') and 'reasoning'
        """
        result = self.router(question=question, format_hint=format_hint)
        
        # Normalize route to valid options with fallback logic
        route = result.route.lower().strip()
        
        # More aggressive normalization - check for partial matches
        if 'rag' in route and route not in ['rag', 'sql', 'hybrid']:
            route = 'rag'
        elif 'sql' in route and 'hybrid' not in route and route not in ['rag', 'sql', 'hybrid']:
            route = 'sql'
        elif 'hybrid' in route or ('sql' in route and 'rag' in route):
            route = 'hybrid'
        
        # If still not valid, use heuristic inference
        if route not in ['rag', 'sql', 'hybrid']:
            route = self._infer_route(question, format_hint)
        
        return dspy.Prediction(route=route, reasoning=result.reasoning)
    
    @staticmethod
    def _infer_route(question: str, format_hint: str) -> str:
        """
        Infer route from question content when LM output is invalid.
        
        Uses heuristic rules based on keywords and format hints.
        Improved logic based on actual question patterns.
        """
        question_lower = question.lower()
        
        # Strong indicators for RAG-only (policy, definitions without data queries)
        rag_indicators = [
            'according to', 'per the', 'what is', 'define', 'definition of',
            'policy', 'rule', 'guideline', 'procedure', 'how to'
        ]
        has_rag_indicators = any(ind in question_lower for ind in rag_indicators)
        
        # Strong indicators for SQL (data aggregation, calculations)
        sql_indicators = [
            'top', 'total', 'sum', 'count', 'average', 'revenue', 
            'quantity', 'margin', 'aov', 'highest', 'lowest', 'maximum', 'minimum',
            'who was', 'which', 'best', 'worst'
        ]
        has_sql_indicators = any(ind in question_lower for ind in sql_indicators)
        
        # Hybrid indicators (mentions both docs and data)
        # These phrases indicate the question needs document context AND database queries
        hybrid_indicators = [
            'as defined in', 'using the', 'per the kpi', 'from the marketing calendar',
            'kpi definition', 'definition from', 'during', 'as defined', 
            'marketing calendar', 'summer', 'winter', 'spring', 'fall', 'classics'
        ]
        has_hybrid_indicators = any(ind in question_lower for ind in hybrid_indicators)
        
        # Check for specific document references that suggest hybrid
        doc_references = ['definition', 'kpi', 'calendar', 'policy', 'docs']
        has_doc_refs = any(ref in question_lower for ref in doc_references)
        
        # Decision logic (priority order matters)
        # 1. If mentions specific doc contexts (calendar, definitions) AND data queries -> hybrid
        if has_hybrid_indicators and has_sql_indicators:
            return 'hybrid'
        
        # 2. If mentions doc references (definition, kpi, calendar) AND data queries -> hybrid
        if has_doc_refs and has_sql_indicators:
            return 'hybrid'
        
        # 3. If mentions docs/definitions but NO data queries -> rag
        if (has_rag_indicators or has_doc_refs) and not has_sql_indicators:
            return 'rag'
        
        # 4. If has data queries but NO doc references -> sql
        if has_sql_indicators and not has_doc_refs and not has_hybrid_indicators:
            return 'sql'
        
        # 5. If only has doc references -> rag
        if has_rag_indicators or has_doc_refs:
            return 'rag'
        
        # Default to hybrid for safety (can use both routes)
        return 'hybrid'


class PlannerModule(dspy.Module):
    """
    Extracts constraints and parameters from a question using context.
    
    Identifies dates, categories, KPI formulas, and entities mentioned in
    the question and supporting documents. Normalizes values into standard formats.
    """
    
    def __init__(self):
        super().__init__()
        self.planner = dspy.ChainOfThought(PlannerSignature)
    
    def forward(self, question: str, retrieved_context: str) -> dspy.Prediction:
        """
        Extract constraints from question and context.
        
        Args:
            question: The user's analytics question
            retrieved_context: Retrieved document chunks
        
        Returns:
            Prediction with date_start, date_end, categories, kpi_formula, entities
        """
        return self.planner(question=question, retrieved_context=retrieved_context)


class NLToSQLModule(dspy.Module):
    """
    Generates SQL from natural language.
    
    Converts a natural language question into syntactically valid SQLite code.
    Handles markdown code block artifacts and cleans the output.
    """
    
    def __init__(self):
        super().__init__()
        self.generator = dspy.ChainOfThought(NLToSQLSignature)
    
    def forward(self, question: str, schema: str, constraints: str, format_hint: str) -> dspy.Prediction:
        """
        Generate SQL from natural language.
        
        Args:
            question: The user's analytics question
            schema: Database schema description
            constraints: Extracted constraints (dates, categories, etc.)
            format_hint: Expected output format
        
        Returns:
            Prediction with 'sql' (cleaned) and 'explanation'
        """
        result = self.generator(
            question=question,
            schema=schema,
            constraints=constraints,
            format_hint=format_hint
        )
        
        # Clean SQL - remove markdown code blocks if present
        sql = self._clean_sql(result.sql)
        
        return dspy.Prediction(sql=sql, explanation=result.explanation)
    
    @staticmethod
    def _clean_sql(sql: str) -> str:
        """Remove markdown code block artifacts and fix common SQL formatting issues."""
        if not sql:
            return ""
        
        # Remove markdown code blocks
        sql = re.sub(r'^```sql\s*', '', sql, flags=re.IGNORECASE | re.MULTILINE)
        sql = re.sub(r'^```\s*', '', sql, flags=re.MULTILINE)
        sql = re.sub(r'\s*```$', '', sql, flags=re.MULTILINE)
        
        # Fix common typos in function names (LM often makes these mistakes)
        sql = re.sub(r'\bstrftfiles\b', 'strftime', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bstrftInstance\b', 'strftime', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bstrfttime\b', 'strftime', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bBETWEDIR\b', 'BETWEEN', sql, flags=re.IGNORECASE)
        sql = re.sub(r'\bBETWEEN\s+AND\s+AND\b', 'BETWEEN', sql, flags=re.IGNORECASE)
        
        # Fix table name inconsistencies (Northwind uses Order_Details, not OrderDetails)
        # But check both - some databases use OrderDetails
        # We'll standardize to Order_Details for Northwind
        sql = re.sub(r'\bOrderDetails\b', 'Order_Details', sql)
        sql = re.sub(r'\b"OrderDetails"\b', '"Order_Details"', sql)
        
        # Remove quotes around SQL keywords (common LM mistake)
        # Fix patterns like "SELECT" or "SELECT column" -> SELECT column
        sql = re.sub(r'"\s*(SELECT|FROM|WHERE|JOIN|INNER|LEFT|RIGHT|OUTER|GROUP|ORDER|HAVING|LIMIT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\s*"', r'\1', sql, flags=re.IGNORECASE)
        
        # Fix patterns where entire SQL statements are wrapped in quotes
        # Remove quotes around complete SQL statements on a line
        lines = sql.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            # If line starts and ends with quotes and contains SQL keywords, remove quotes
            if line.startswith('"') and line.endswith('"') and any(kw in line.upper() for kw in ['SELECT', 'FROM', 'WHERE', 'JOIN', 'GROUP', 'ORDER']):
                line = line[1:-1]  # Remove surrounding quotes
            # Remove quotes around SQL keywords in the middle of lines
            line = re.sub(r'"\s*(SELECT|FROM|WHERE|JOIN|GROUP|ORDER|BY|AS|ON|AND|OR|IN|NOT|EXISTS|HAVING|LIMIT)\s*"', r'\1', line, flags=re.IGNORECASE)
            cleaned_lines.append(line)
        sql = '\n'.join(cleaned_lines)
        
        # Fix broken quote patterns like "SELECT column" -> SELECT column
        sql = re.sub(r'"\s*([A-Z_][A-Z0-9_]*)\s*"', r'\1', sql, flags=re.IGNORECASE)
        
        # Remove any remaining stray quotes around SQL keywords
        sql = re.sub(r'"\s*(SELECT|FROM|WHERE|JOIN|GROUP|ORDER|BY|AS|ON|AND|OR|IN|NOT|EXISTS|HAVING|LIMIT|COUNT|SUM|AVG|MAX|MIN|ROUND)\s*"', r'\1', sql, flags=re.IGNORECASE)
        
        # Fix broken equals signs like "WHERE 1"="1 -> WHERE 1=1
        sql = re.sub(r'=\s*"', '=', sql)
        sql = re.sub(r'"\s*=', '=', sql)
        sql = re.sub(r'=\s*"([^"]*)"', r'=\1', sql)
        
        # Fix incomplete date ranges (common LM mistake)
        # Fix patterns like BETWEEN '1997-12' AND '%d' -> BETWEEN '1997-12-01' AND '1997-12-31'
        sql = re.sub(r"BETWEEN\s+'(\d{4}-\d{2})'\s+AND\s+'%d'", r"BETWEEN '\1-01' AND '\1-31'", sql, flags=re.IGNORECASE)
        sql = re.sub(r"BETWEEN\s+'(\d{4}-\d{2})'\s+AND\s+'", r"BETWEEN '\1-01' AND '\1-31'", sql, flags=re.IGNORECASE)
        
        # Fix strftime with wrong syntax (common mistake: strftime('year', ...) instead of strftime('%Y', ...))
        sql = re.sub(r"strftime\s*\(\s*'year'\s*,\s*", "strftime('%Y', ", sql, flags=re.IGNORECASE)
        sql = re.sub(r"strftime\s*\(\s*'month'\s*,\s*", "strftime('%m', ", sql, flags=re.IGNORECASE)
        sql = re.sub(r"strftime\s*\(\s*'day'\s*,\s*", "strftime('%d', ", sql, flags=re.IGNORECASE)
        
        # Clean up multiple spaces
        sql = re.sub(r'\s+', ' ', sql)
        sql = re.sub(r'\s*\n\s*', '\n', sql)
        
        return sql.strip()


class SQLRepairModule(dspy.Module):
    """
    Repairs failed SQL queries.
    
    When SQL execution fails, uses chain-of-thought reasoning to identify
    and fix the issue. Provides a recovery mechanism for SQL generation failures.
    """
    
    def __init__(self):
        super().__init__()
        self.repairer = dspy.ChainOfThought(SQLRepairSignature)
    
    def forward(self, original_sql: str, error_message: str, schema: str, question: str) -> dspy.Prediction:
        """
        Repair a failed SQL query.
        
        Args:
            original_sql: The SQL query that failed
            error_message: Error message from execution
            schema: Database schema for reference
            question: Original question for context
        
        Returns:
            Prediction with 'repaired_sql' (cleaned) and 'fix_explanation'
        """
        result = self.repairer(
            original_sql=original_sql,
            error_message=error_message,
            schema=schema,
            question=question
        )
        
        # Clean SQL
        sql = NLToSQLModule._clean_sql(result.repaired_sql)
        
        return dspy.Prediction(repaired_sql=sql, fix_explanation=result.fix_explanation)


class SynthesizerModule(dspy.Module):
    """
    Synthesizes final answers from SQL results and context.
    
    Interprets raw SQL results in business context and formats them
    according to specifications. Includes confidence scoring.
    """
    
    def __init__(self):
        super().__init__()
        self.synthesizer = dspy.ChainOfThought(SynthesizerSignature)
    
    def forward(self, question: str, format_hint: str, sql_result: str, retrieved_context: str) -> dspy.Prediction:
        """
        Synthesize final answer from data and context.
        
        Args:
            question: The user's analytics question
            format_hint: Expected output format
            sql_result: SQL execution result (rows and columns)
            retrieved_context: Relevant document context
        
        Returns:
            Prediction with 'final_answer', 'explanation', 'confidence'
        """
        return self.synthesizer(
            question=question,
            format_hint=format_hint,
            sql_result=sql_result,
            retrieved_context=retrieved_context
        )


class RAGAnswerModule(dspy.Module):
    """
    Answers questions using only RAG.
    
    For questions best answered by document retrieval alone, provides
    answers grounded in retrieved context with source references.
    """
    
    def __init__(self):
        super().__init__()
        self.answerer = dspy.ChainOfThought(RAGAnswerSignature)
    
    def forward(self, question: str, format_hint: str, retrieved_context: str) -> dspy.Prediction:
        """
        Answer question using only retrieved context.
        
        Args:
            question: The user's question
            format_hint: Expected output format
            retrieved_context: Retrieved document chunks
        
        Returns:
            Prediction with 'answer' and 'explanation'
        """
        return self.answerer(
            question=question,
            format_hint=format_hint,
            retrieved_context=retrieved_context
        )


# ============================================
# DSPy Optimization Functions
# ============================================

def create_router_training_data(sample_data_path: Optional[str] = None) -> List[dspy.Example]:
    """
    Create training examples for router optimization from sample data file.
    
    Args:
        sample_data_path: Path to JSONL file with sample questions.
                         If None, uses default path relative to this module.
    
    Returns:
        List of DSPy Example objects with question, format_hint, and inferred route.
    
    Raises:
        FileNotFoundError: If sample data file is not found.
    """
    import os
    
    # Determine sample data path
    if sample_data_path is None:
        # Default: look for sample data in parent directory
        module_dir = os.path.dirname(os.path.abspath(__file__))
        sample_data_path = os.path.join(module_dir, '..', 'sample_questions_hybrid_eval.jsonl')
    
    sample_data_path = os.path.abspath(sample_data_path)
    
    if not os.path.exists(sample_data_path):
        raise FileNotFoundError(
            f"Sample data file not found at {sample_data_path}. "
            f"Please ensure sample_questions_hybrid_eval.jsonl exists in the project root."
        )
    
    examples = []
    route_mapping = {
        'rag': 'rag',
        'sql': 'sql',
        'hybrid': 'hybrid'
    }
    
    try:
        with open(sample_data_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    item = json.loads(line)
                    question = item.get('question', '')
                    format_hint = item.get('format_hint', '')
                    question_id = item.get('id', f'sample_{line_num}')
                    
                    # Infer route from question ID prefix if available
                    route = _infer_route_from_id(question_id)
                    
                    if question and format_hint and route:
                        example = dspy.Example(
                            question=question,
                            format_hint=format_hint,
                            route=route
                        ).with_inputs("question", "format_hint")
                        examples.append(example)
                
                except json.JSONDecodeError as e:
                    console_warn(f"Skipping malformed JSON at line {line_num}: {e}")
                    continue
        
        if not examples:
            raise ValueError(f"No valid examples found in {sample_data_path}")
        
        return examples
    
    except Exception as e:
        raise RuntimeError(f"Error loading training data from {sample_data_path}: {e}")


def _infer_route_from_id(question_id: str) -> Optional[str]:
    """
    Infer the route (rag, sql, hybrid) from question ID prefix.
    
    Args:
        question_id: Question identifier that may contain route prefix.
    
    Returns:
        Route type ('rag', 'sql', or 'hybrid') or None if not determinable.
    """
    question_id_lower = question_id.lower()
    
    # Check ID prefix for route indicator
    if question_id_lower.startswith('rag'):
        return 'rag'
    elif question_id_lower.startswith('sql'):
        return 'sql'
    elif question_id_lower.startswith('hybrid'):
        return 'hybrid'
    
    return None


def console_warn(message: str) -> None:
    """Helper function for console warnings (for backward compatibility)."""
    import sys
    print(f"⚠ Warning: {message}", file=sys.stderr)


def router_accuracy_metric(example, prediction, trace=None) -> float:
    """
    Metric for evaluating router accuracy.
    
    Compares predicted route against expected route with case-insensitive matching.
    
    Args:
        example: Example with 'route' field
        prediction: Prediction with 'route' field
        trace: Optional trace information (unused)
    
    Returns:
        1.0 if routes match, 0.0 otherwise
    """
    expected = example.route.lower().strip()
    predicted = prediction.route.lower().strip()
    return 1.0 if expected == predicted else 0.0


def optimize_router(lm, sample_data_path: Optional[str] = None, train_set: Optional[List[dspy.Example]] = None) -> RouterModule:
    """
    Optimize the router module using DSPy's BootstrapFewShot.
    
    Trains the router on sample questions to improve its routing decisions
    through few-shot example selection.
    
    Args:
        lm: DSPy language model instance
        sample_data_path: Optional path to sample questions JSONL file.
                         If None, uses default location. Ignored if train_set is provided.
        train_set: Optional pre-split training examples. If provided, uses these
                   instead of loading from file. This allows proper train/eval splitting.
    
    Returns:
        Optimized RouterModule instance
    
    Raises:
        FileNotFoundError: If sample data file not found and train_set is None
        ImportError: If dspy.teleprompt not available
        ValueError: If train_set is empty
    
    Note:
        Requires DSPy with teleprompt module installed:
        pip install dspy-ai[teleprompt]
    """
    try:
        from dspy.teleprompt import BootstrapFewShot
    except ImportError as e:
        raise ImportError(
            "BootstrapFewShot not available. Install with: "
            "pip install dspy-ai[teleprompt]"
        ) from e
    
    # Configure DSPy with the language model
    dspy.configure(lm=lm)
    
    # Use provided train_set or load from file
    if train_set is not None:
        trainset = train_set
        if len(trainset) == 0:
            raise ValueError("train_set cannot be empty")
    else:
        # Create training data from sample file
        try:
            trainset = create_router_training_data(sample_data_path)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Cannot optimize router: {e}"
            ) from e
    
    # Adjust optimizer settings based on dataset size
    # For very small datasets, use fewer demos
    max_demos = min(4, max(2, len(trainset) // 2))
    
    # Create optimizer
    optimizer = BootstrapFewShot(
        metric=router_accuracy_metric,
        max_bootstrapped_demos=max_demos,
        max_labeled_demos=max_demos,
        init_seed=42  # For reproducibility
    )
    
    # Create and optimize base module
    router = RouterModule()
    optimized_router = optimizer.compile(router, trainset=trainset)
    
    return optimized_router