import json
import sqlite3
from datetime import date, datetime
from typing import List, Optional, Literal, Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

app = FastAPI(title="API de Tareas", version="1.0.0")

DB_PATH = "tasks.db"


# ---------------------------
# 1) Modelos (JSON <-> Python)
# ---------------------------

class TaskCreate(BaseModel):
    title: str = Field(min_length=3, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    priority: int = Field(default=3, ge=1, le=5)
    tags: List[str] = Field(default_factory=list)
    due_date: Optional[date] = None


class Task(TaskCreate):
    id: int
    status: Literal["todo", "doing", "done"] = "todo"
    created_at: datetime
    updated_at: datetime


class TaskUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=3, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    priority: Optional[int] = Field(default=None, ge=1, le=5)
    tags: Optional[List[str]] = None
    due_date: Optional[date] = None
    status: Optional[Literal["todo", "doing", "done"]] = None


# ---------------------------
# 2) Utilidades
# ---------------------------

def normalize_tags(tags: List[str]) -> List[str]:
    cleaned: List[str] = []
    seen = set()
    for t in tags:
        t2 = (t or "").strip().lower()
        if not t2:
            continue
        if t2 in seen:
            continue
        seen.add(t2)
        cleaned.append(t2)
    return cleaned


def now_utc() -> datetime:
    return datetime.utcnow()


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # permite acceder por nombre de columna
    return conn


def init_db() -> None:
    """
    Crea la tabla si no existe.
    Tipos en SQLite:
      - TEXT para strings y fechas ISO
      - INTEGER para ints
    Timestamps y fechas los guardamos en ISO.
    Tags las guardamos como JSON (texto).
    """
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT,
                priority INTEGER NOT NULL,
                tags_json TEXT NOT NULL,
                due_date TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def row_to_task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        title=row["title"],
        description=row["description"],
        priority=row["priority"],
        tags=json.loads(row["tags_json"]),
        due_date=date.fromisoformat(row["due_date"]) if row["due_date"] else None,
        status=row["status"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def fetch_task_or_404(task_id: int) -> Task:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Task no encontrada")
        return row_to_task(row)


# ---------------------------
# 3) Arranque: inicializar DB
# ---------------------------

@app.on_event("startup")
def on_startup():
    init_db()


# ---------------------------
# 4) Endpoints base
# ---------------------------

@app.get("/")
def root():
    return {"message": "API de Tareas funcionando (SQLite)"}


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------
# 5) CRUD con SQLite
# ---------------------------

@app.post("/tasks", response_model=Task, status_code=201)
def create_task(payload: TaskCreate):
    created = now_utc()
    updated = created

    title = payload.title.strip()
    description = payload.description.strip() if payload.description else None
    tags = normalize_tags(payload.tags)
    tags_json = json.dumps(tags, ensure_ascii=False)
    due_date_iso = payload.due_date.isoformat() if payload.due_date else None

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO tasks (title, description, priority, tags_json, due_date, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                description,
                payload.priority,
                tags_json,
                due_date_iso,
                "todo",
                created.isoformat(),
                updated.isoformat(),
            ),
        )
        conn.commit()
        task_id = cur.lastrowid

    return fetch_task_or_404(task_id)


@app.get("/tasks", response_model=List[Task])
def list_tasks(
    status: Optional[Literal["todo", "doing", "done"]] = None,
    q: Optional[str] = None,
    tag: Optional[str] = None,
    priority_min: Optional[int] = Query(default=None, ge=1, le=5),
    priority_max: Optional[int] = Query(default=None, ge=1, le=5),
):
    sql = "SELECT * FROM tasks WHERE 1=1"
    params: List[Any] = []

    if status is not None:
        sql += " AND status = ?"
        params.append(status)

    if q:
        q2 = f"%{q.strip().lower()}%"
        sql += " AND (lower(title) LIKE ? OR lower(coalesce(description, '')) LIKE ?)"
        params.extend([q2, q2])

    # Tags están en JSON: en SQLite simple, filtramos en Python (didáctico)
    # (Más adelante podríamos normalizar tags a otra tabla para consultas eficientes.)
    if priority_min is not None:
        sql += " AND priority >= ?"
        params.append(priority_min)

    if priority_max is not None:
        sql += " AND priority <= ?"
        params.append(priority_max)

    with get_conn() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()

    tasks = [row_to_task(r) for r in rows]

    if tag:
        tag2 = tag.strip().lower()
        tasks = [t for t in tasks if tag2 in t.tags]

    return tasks


@app.get("/tasks/{task_id}", response_model=Task)
def get_task(task_id: int):
    return fetch_task_or_404(task_id)


@app.patch("/tasks/{task_id}", response_model=Task)
def update_task(task_id: int, payload: TaskUpdate):
    # 1) Cargar actual
    task = fetch_task_or_404(task_id)
    updated = now_utc()

    # 2) Aplicar cambios (solo lo que venga)
    if payload.title is not None:
        task.title = payload.title.strip()

    if payload.description is not None:
        task.description = payload.description.strip() if payload.description else None

    if payload.priority is not None:
        task.priority = payload.priority

    if payload.tags is not None:
        task.tags = normalize_tags(payload.tags)

    if payload.due_date is not None:
        task.due_date = payload.due_date

    if payload.status is not None:
        task.status = payload.status

    task.updated_at = updated

    # 3) Persistir
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE tasks
            SET title = ?, description = ?, priority = ?, tags_json = ?, due_date = ?, status = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                task.title,
                task.description,
                task.priority,
                json.dumps(task.tags, ensure_ascii=False),
                task.due_date.isoformat() if task.due_date else None,
                task.status,
                task.updated_at.isoformat(),
                task.id,
            ),
        )
        conn.commit()

    return fetch_task_or_404(task_id)


@app.post("/tasks/{task_id}/complete", response_model=Task)
def complete_task(task_id: int):
    task = fetch_task_or_404(task_id)
    task.status = "done"
    task.updated_at = now_utc()

    with get_conn() as conn:
        conn.execute(
            "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
            (task.status, task.updated_at.isoformat(), task.id),
        )
        conn.commit()

    return fetch_task_or_404(task_id)


@app.delete("/tasks/{task_id}", status_code=204)
def delete_task(task_id: int):
    # Comprobar existencia
    _ = fetch_task_or_404(task_id)

    with get_conn() as conn:
        conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        conn.commit()

    return None


@app.get("/metrics")
def metrics():
    today = date.today()

    with get_conn() as conn:
        rows = conn.execute("SELECT status, due_date, tags_json FROM tasks").fetchall()

    by_status = {"todo": 0, "doing": 0, "done": 0}
    overdue = 0
    tag_counts = {}

    for r in rows:
        st = r["status"]
        by_status[st] = by_status.get(st, 0) + 1

        dd = r["due_date"]
        if dd:
            d = date.fromisoformat(dd)
            if d < today and st != "done":
                overdue += 1

        tags = json.loads(r["tags_json"])
        for tg in tags:
            tag_counts[tg] = tag_counts.get(tg, 0) + 1

    top_tags = sorted(
        [{"tag": k, "count": v} for k, v in tag_counts.items()],
        key=lambda x: x["count"],
        reverse=True
    )[:5]

    return {
        "total": sum(by_status.values()),
        "by_status": by_status,
        "overdue": overdue,
        "top_tags": top_tags
    }
