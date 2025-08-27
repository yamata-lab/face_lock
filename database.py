import sqlite3
import numpy as np
import io
import logging

def adapt_array(arr):
    out = io.BytesIO()
    np.save(out, arr)
    out.seek(0)
    return sqlite3.Binary(out.read())

def convert_array(text):
    out = io.BytesIO(text)
    out.seek(0)
    return np.load(out)

sqlite3.register_adapter(np.ndarray, adapt_array)
sqlite3.register_converter("array", convert_array)

class DatabaseManager:
    def __init__(self, db_path='face_access_system.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES, check_same_thread=False)
        self.setup_tables()
        logging.info(f"Database connected at {db_path}")

    def setup_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                embedding array NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS access_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                status TEXT NOT NULL,
                liveness_passed BOOLEAN,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        self.conn.commit()

    def add_user(self, name, embedding):
        try:
            with self.conn:
                self.conn.execute("INSERT INTO users (name, embedding) VALUES (?, ?)", (name, embedding))
            logging.info(f"User '{name}' added to the database.")
            return True
        except sqlite3.IntegrityError:
            logging.warning(f"User '{name}' already exists in the database.")
            return False

    def get_all_users(self):
        with self.conn:
            cursor = self.conn.execute("SELECT name, embedding FROM users")
            users = cursor.fetchall()
            if not users:
                return [], []
            names, embeddings = zip(*users)
            return list(names), list(embeddings)

    def log_access(self, user_name, status, liveness_passed):
        user_id = None
        if user_name != "Unknown":
            with self.conn:
                cursor = self.conn.execute("SELECT id FROM users WHERE name = ?", (user_name,))
                result = cursor.fetchone()
                if result:
                    user_id = result[0]
        
        with self.conn:
            self.conn.execute(
                "INSERT INTO access_logs (user_id, status, liveness_passed) VALUES (?, ?, ?)",
                (user_id, status, liveness_passed)
            )
