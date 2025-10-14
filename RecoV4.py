from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import List, Dict, Tuple
from fastapi import FastAPI, Form, Query
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from unidecode import unidecode
import spacy
from fastapi.staticfiles import StaticFiles

#Váriaveis Globais que armazenam o estado do modelo
ITEM_MATRIX = None
ITEM_IDS: List[int] = []

#Caminho do Banco de dados
DB_PATH = Path("reco.db")

#Cria instância e disponibiliza do serviço da logo UnB
app = FastAPI(title="Recomendador por Conteúdo com TF-IDF")
app.mount("/static", StaticFiles(directory="static"), name="static")

#Conjunto de pipelines pré-treinados para processar texto em português
''' Faz a:
Tokenização: segmenta o texto em tokens.
Morfologia e POS-tagging: atribui categorias gramaticais e traços morfológicos (gênero, número etc.).
Lemmatização: reduz palavras à forma canônica (“baterias” -> “bateria”).
Regras de atributos (attribute_ruler): normalizações/padrões linguísticos.
(Opcional) Parser: dependências sintáticas (sujeito, objeto, modificadores).
(Opcional) NER: reconhecimento de entidades nomeadas (pessoas, locais etc.).
(Opcional) TextCat: classificação de textos.
'''
NLP = spacy.load("pt_core_news_sm", disable=["parser","ner","textcat"])
# Disable para alguns confs que custam mais processamento

# O que não deve ser levado em consideração na vetorização
PT_STOPWORDS_RAW = [
    "a","à","as","às","o","os","um","uma","uns","umas",
    "de","da","do","das","dos","d","em","no","na","nos","nas",
    "por","para","com","sem","sobre","entre","após","antes","contra",
    "e","ou","mas","também","como","que","porque","pois","se","nao","não",
    "ser","estar","ter","haver","vai","vão","foi","foram","era","eram",
    "eu","tu","ele","ela","eles","elas","nós","vos","você","vocês"
]
PT_STOPWORDS = set(unidecode(w.lower()) for w in PT_STOPWORDS_RAW)

#Como o texto é cortado
TOKEN_RE = re.compile(r"(?u)\b[\w\.]{2,}\b") 

def analyzer_pt_spacy(text: str):
    doc = NLP(text.lower())                  # 1) minúsculas e pipeline spaCy
    toks = []
    for t in doc:
        lemma = unidecode(t.lemma_)          # 2) lematiza e remove acentos
        for tok in TOKEN_RE.findall(lemma):  # 3) tokeniza com sua regex (mantém 6.5, 5.3, 108mp etc.)
            if tok in PT_STOPWORDS or len(tok) < 2:  # 4) filtra stopwords e ruídos
                continue
            toks.append(tok)                  # 5) coleta tokens “bons”
    return toks


VECTORIZER = TfidfVectorizer(
    analyzer=analyzer_pt_spacy,
    ngram_range=(1, 2),   # até 2 palavras
    min_df=1
)

# HTML

def page(title: str, body: str) -> HTMLResponse:
    html = f"""
    <!doctype html>
    <html lang="pt-br">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>{title}</title>
      <style>
        :root {{
          /* Paleta UnB */
          --unb-blue: #003366;
          --unb-blue-900: #001e3c;
          --unb-green: #00923F;

          /* Tema */
          --bg: var(--unb-blue-900);
          --card: #0b2a4a;
          --ink: #f1f5f9;
          --muted: #b6c2cf;
          --primary: var(--unb-green);
        }}
        * {{ box-sizing: border-box; font-family: ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial; }}
        body {{
          margin: 0;
          background: radial-gradient(1200px 600px at 20% 0%, #05203f 0%, var(--bg) 55%, #061a33 100%);
          color: var(--ink);
        }}
        .wrap {{ max-width: 960px; margin: 0 auto; padding: 24px; }}
        header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; }}
        .brand {{ display: flex; align-items: center; gap: 14px; }}
        .brand .logo {{ height: 72px; width: auto; display: block; }}
        h1 {{ font-size: 22px; margin: 0; letter-spacing: .3px; }}
        a {{ color: var(--primary); text-decoration: none; }}
        .card {{
          background: linear-gradient(180deg, rgba(255,255,255,.04), rgba(255,255,255,.02));
          border: 1px solid rgba(255,255,255,.10);
          border-radius: 14px;
          padding: 18px; margin: 10px 0;
        }}
        .btn {{
          background: var(--primary); color: #001e3c;
          border: none; padding: 10px 14px;
          border-radius: 10px; font-weight: 600; cursor: pointer;
        }}
        .btn:hover {{ filter: brightness(1.05); }}
        .field {{ display: grid; gap: 6px; margin: 10px 0; }}
        input[type=text], input[type=email], textarea {{
          width: 100%; padding: 10px 12px;
          background: #07192e; color: var(--ink);
          border: 1px solid rgba(255,255,255,.10); border-radius: 10px;
        }}
        textarea {{ min-height: 120px; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border-bottom: 1px solid rgba(255,255,255,.10); padding: 8px; text-align: left; }}
        th {{ color: var(--muted); font-weight: 600; }}
        .muted {{ color: var(--muted); font-size: 13px; }}
        .pill {{
          display: inline-block; padding: 4px 8px;
          border: 1px solid rgba(255,255,255,.18);
          border-radius: 999px; font-size: 12px; margin: 2px 4px 2px 0;
        }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <header>
          <div class="brand">
            <img src="/static/unb-logo.png" alt="UnB" class="logo" />
            <h1>PROJETO 1 - INTRODUCAO A INTELIGENCIA ARTIFICIAL UnB COM TF-IDF</h1>
          </div>
          <nav>
            <a href="/">Início</a>
            <span class="muted"> · </span>
            <a href="/admin/matriz">Matriz de utilidade</a>
            <span class="muted"> · </span>
            <a href="/admin/db">Banco de dados</a>
          </nav>
        </header>
        {body}
      </div>
    </body>
    </html>
    """
    return HTMLResponse(html)


# BANCO DE DADOS

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db() -> None:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            profile_text TEXT
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS features (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            term TEXT NOT NULL,
            FOREIGN KEY(product_id) REFERENCES products(id)
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS utility_matrix (
            product_id INTEGER NOT NULL,
            term TEXT NOT NULL,
            weight REAL NOT NULL,
            PRIMARY KEY (product_id, term),
            FOREIGN KEY(product_id) REFERENCES products(id)
        )
        """)
        conn.commit()


def table_is_empty(conn: sqlite3.Connection, table: str) -> bool:
    cur = conn.execute(f"SELECT COUNT(1) AS n FROM {table}")
    return cur.fetchone()[0] == 0


def seed_products() -> None:
    
    with get_conn() as conn:
        if not table_is_empty(conn, "products"):
            return
        
        products = [
            (1, "Samsung S22", "Telefone com custo beneficio"),
            (2, "Notebook Samsung Book", "Portátil e grande autonomia da bateria"),
            (3, "Samsung Galaxy Buds 3", "Áudio imersivo para trabalho e lazer")
        ]
        conn.executemany("INSERT INTO products(id, name, description) VALUES(?,?,?)", products)
        
        features = [
            # Produto 1
            (1, "tela oled 6.5"),
            (1, "camera 108mp"),
            (1, "bateria longa duracao"),
            # Produto 2
            (2, "processador i7"),
            (2, "ssd 512gb"),
            (2, "tela 15 polegadas"),
            # Produto 3
            (3, "cancelamento ruido ativo"),
            (3, "bluetooth 5.3"),
            (3, "Design moderno"),
        ]
        conn.executemany("INSERT INTO features(product_id, term) VALUES(?,?)", features)
        conn.commit()

# TF-IDF e Matriz de Utilidade

def build_tfidf_and_store() -> None:
    """Cria o vocabulário TF-IDF a partir das características dos produtos e
    grava a matriz de utilidade (peso TF-IDF por termo em cada produto)."""
    global VECTORIZER, ITEM_MATRIX, ITEM_IDS
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT p.id AS pid, GROUP_CONCAT(f.term, ' ') AS doc
            FROM products p
            JOIN features f ON f.product_id = p.id
            GROUP BY p.id
            ORDER BY p.id
            """
        ).fetchall()
        if not rows:
            return

        ITEM_IDS = [r["pid"] for r in rows]
        docs = [r["doc"] for r in rows]

      
        ITEM_MATRIX = VECTORIZER.fit_transform(docs)  # shape: n_items x n_terms

        # persiste a matriz de utilidade (Item x Termo x Peso)
        conn.execute("DELETE FROM utility_matrix")
        feature_names = VECTORIZER.get_feature_names_out()

        payload_all = []
        for row_i, pid in enumerate(ITEM_IDS):
            coo = ITEM_MATRIX[row_i].tocoo()
            for col, val in zip(coo.col, coo.data):
                term = feature_names[col]
                payload_all.append((pid, term, float(val)))

        if payload_all:
            conn.executemany(
                "INSERT INTO utility_matrix(product_id, term, weight) VALUES (?,?,?)",
                payload_all
            )
        conn.commit()

def recommend_for_text(profile_text: str, top_k: int = 3) -> List[Tuple[int, float]]:

    """Gera recomendações com base no texto do perfil do usuário.
    Retorna lista de tuplas (product_id, score) ordenada por score desc."""

    global VECTORIZER, ITEM_MATRIX, ITEM_IDS
    if VECTORIZER is None or ITEM_MATRIX is None:
        build_tfidf_and_store()
    if VECTORIZER is None or ITEM_MATRIX is None:
        return []
    q = VECTORIZER.transform([profile_text])
    sims = cosine_similarity(q, ITEM_MATRIX)[0]
    scored = sorted(zip(ITEM_IDS, sims), key=lambda x: x[1], reverse=True)
    return scored[:top_k]

#ROTAS

@app.on_event("startup")
def _startup():
    init_db()
    seed_products()
    build_tfidf_and_store()


@app.get("/", response_class=HTMLResponse)
async def home():
    body = f"""
    <div class=\"card\">
      <h2>Cadastro de novo usuário</h2>
      <form method=\"post\" action=\"/register\"> 
        <div class=\"field\">
          <label>Nome</label>
          <input type=\"text\" name=\"name\" required placeholder=\"Seu nome\">
        </div>
        <div class=\"field\">
          <label>E-mail</label>
          <input type=\"email\" name=\"email\" required placeholder=\"voce@email.com\">
          <div class=\"muted\">O e-mail identifica você no sistema. Não há autenticação, é apenas um exemplo didático.</div>
        </div>
        <button class=\"btn\">Criar conta</button>
      </form>
    </div>
    """
    return page("Início", body)


@app.post("/register")
async def register(name: str = Form(...), email: str = Form(...)):
    with get_conn() as conn:
        try:
            cur = conn.execute("INSERT INTO users(name, email) VALUES(?,?)", (name, email))
            uid = cur.lastrowid
            conn.commit()
        except sqlite3.IntegrityError:
            
            row = conn.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
            uid = row["id"]
    return RedirectResponse(url=f"/perfil?user_id={uid}", status_code=303)


@app.get("/perfil", response_class=HTMLResponse)
async def profile(user_id: int):
    
    with get_conn() as conn:
        feats = conn.execute("SELECT term FROM features ORDER BY product_id, id").fetchall()
        example_terms = " ".join([r["term"] for r in feats])
    body = f"""
    <div class=\"card\">
      <h2>Perfil de interesses</h2>
      <form method=\"post\" action=\"/recomendacoes\"> 
        <input type=\"hidden\" name=\"user_id\" value=\"{user_id}\"> 
        <div class=\"field\">
          <label>Descreva seus interesses</label>
          <textarea name=\"profile_text\" placeholder=\"Exemplos: 'tela oled', 'bateria longa duracao', 'cancelamento ruido'\"></textarea>
          
        </div>
        <button class=\"btn\">Gerar recomendações</button>
      </form>
    </div>
    """
    return page("Perfil", body)


@app.post("/recomendacoes", response_class=HTMLResponse)
async def recommendations(user_id: int = Form(...), profile_text: str = Form("")):
    with get_conn() as conn:
        conn.execute("UPDATE users SET profile_text=? WHERE id=?", (profile_text, user_id))
        conn.commit()
        ranked = recommend_for_text(profile_text, top_k=3)
        
        prods = {row["id"]: row for row in conn.execute("SELECT * FROM products").fetchall()}
        feats_by_prod: Dict[int, List[str]] = {}
        for row in conn.execute("SELECT product_id, term FROM features ORDER BY id").fetchall():
            feats_by_prod.setdefault(row["product_id"], []).append(row["term"])
    
    if not ranked:
        items_html = "<p>Nenhuma recomendação no momento.</p>"
    else:
        rows_html = []
        for pid, score in ranked:
            p = prods.get(pid)
            feats_html = "".join([f"<span class='pill'>{t}</span>" for t in feats_by_prod.get(pid, [])])
            rows_html.append(f"""
            <tr>
              <td><strong>{p['name']}</strong><div class=\"muted\">{p['description']}</div></td>
              <td>{feats_html}</td>
              <td>{score:.4f}</td>
            </tr>
            """)
        items_html = f"""
        <table>
          <thead><tr><th>Produto</th><th>Características</th><th>Score</th></tr></thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
        """
    body = f"""
    <div class=\"card\">
      <h2>Ranking de Recomendações</h2>
      <div class=\"muted\">O score é o cosseno entre o seu perfil TF-IDF e o vetor TF-IDF de cada produto.</div>
      {items_html}
      <div style=\"margin-top:14px\"><a href=\"/perfil?user_id={user_id}\">Editar perfil</a></div>
    </div>
    """
    return page("Recomendações", body)


@app.get("/admin/matriz", response_class=HTMLResponse)
async def show_matrix():
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT p.name AS produto, m.term AS termo, ROUND(m.weight, 6) AS peso
            FROM utility_matrix m
            JOIN products p ON p.id = m.product_id
            ORDER BY p.id, m.term
            """
        ).fetchall()
    
    if not rows:
        table_html = "<p>Matriz vazia. Verifique se há produtos e características.</p>"
    else:
        tr = []
        for r in rows:
            tr.append(f"<tr><td>{r['produto']}</td><td>{r['termo']}</td><td>{r['peso']}</td></tr>")
        table_html = f"""
        <table>
          <thead><tr><th>Produto</th><th>Termo</th><th>Peso TF-IDF</th></tr></thead>
          <tbody>{''.join(tr)}</tbody>
        </table>
        <p class=\"muted\">Esta tabela representa a matriz de utilidade Item x Termo. Cada peso é o TF-IDF do termo no item.</p>
        """
    body = f"""
    <div class=\"card\">
      <h2>Matriz de utilidade</h2>
      {table_html}
      <div class=\"muted\">Reconstrua a matriz reiniciando o app após alterar características.</div>
    </div>
    """
    return page("Matriz de utilidade", body)


# VISUALIZAÇAO DO BANCO DE DADOS

def list_db_tables() -> List[str]:
    with get_conn() as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        return [r["name"] for r in rows]


def html_escape(s: object) -> str:
    return (str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;"))


@app.get("/admin/db", response_class=HTMLResponse)
async def admin_db():
    tables = list_db_tables()
    rows_html = []
    with get_conn() as conn:
        for t in tables:
            n = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            rows_html.append(f"<tr><td><a href='/admin/db/{t}'>{t}</a></td><td>{n}</td><td><a href='/admin/export?table={t}'>CSV</a></td></tr>")
    body = f"""
    <div class=\"card\">
      <h2>Banco de dados</h2>
      <p class=\"muted\">Visualize e exporte as tabelas do reco.db.</p>
      <table>
        <thead><tr><th>Tabela</th><th>Linhas</th><th>Exportar</th></tr></thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
    """
    return page("Banco de dados", body)


@app.get("/admin/db/{table_name}", response_class=HTMLResponse)
async def admin_db_table(table_name: str, page: int = Query(1, ge=1), pagesize: int = Query(25, ge=1, le=200)):
    tables = set(list_db_tables())
    if table_name not in tables:
        return page("Tabela inválida", f"<div class='card'><p>Tabela desconhecida: {html_escape(table_name)}</p><div><a href='/admin/db'>Voltar</a></div></div>")
    offset = (page - 1) * pagesize
    with get_conn() as conn:
        cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()]
        total = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        rows = conn.execute(f"SELECT * FROM {table_name} LIMIT ? OFFSET ?", (pagesize, offset)).fetchall()
    head = "".join(f"<th>{html_escape(c)}</th>" for c in cols)
    body_rows = []
    for r in rows:
        tds = "".join(f"<td>{html_escape(r[c])}</td>" for c in cols)
        body_rows.append(f"<tr>{tds}</tr>")
    prev_link = f"<a href='/admin/db/{table_name}?page={page-1}&pagesize={pagesize}'>Anterior</a>" if page > 1 else "<span class='muted'>Anterior</span>"
    next_link = f"<a href='/admin/db/{table_name}?page={page+1}&pagesize={pagesize}'>Próxima</a>" if (offset + pagesize) < total else "<span class='muted'>Próxima</span>"
    table_html = f"""
    <div class=\"card\">
      <h2>Tabela: {html_escape(table_name)}</h2>
      <div class=\"muted\">Total: {total} · Página {page}</div>
      <div style=\"margin:8px 0\">{prev_link} · {next_link} · <a href=\"/admin/export?table={table_name}\">Baixar CSV</a> · <a href=\"/admin/db\">Voltar</a></div>
      <table>
        <thead><tr>{head}</tr></thead>
        <tbody>{''.join(body_rows) if body_rows else "<tr><td class='muted' colspan='99'>Sem dados</td></tr>"}</tbody>
      </table>
    </div>
    """
    return page(f"Tabela {table_name}", table_html)


@app.get("/admin/export")
async def admin_export(table: str):
    tables = set(list_db_tables())
    if table not in tables:
        return RedirectResponse(url="/admin/db", status_code=302)
    import csv, io
    with get_conn() as conn:
        cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
    sio = io.StringIO()
    w = csv.writer(sio)
    w.writerow(cols)
    for row in rows:
        w.writerow([row[c] for c in cols])
    return Response(
        content=sio.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={table}.csv"}
    )

if __name__ == "__main__":
    
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
