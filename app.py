import csv
import io
import math
import os
import re
import sqlite3
import threading
import time
import unicodedata
from datetime import datetime
import cv2
from flask import Flask, render_template, Response, request, jsonify
from jinja2 import ChoiceLoader, FileSystemLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATES_DIR)
app.jinja_loader = ChoiceLoader([
    FileSystemLoader(TEMPLATES_DIR),
    FileSystemLoader(BASE_DIR),
])
DB_PATH = os.path.join(BASE_DIR, "tcc_respostas.db")
SCHEMA_PATH = os.path.join(BASE_DIR, "schema.sql")
db_lock = threading.Lock()
cache_lock = threading.Lock()

# Cache em memória para evitar gravações repetidas no SQLite a cada frame
# Chave: (turma_id, questao_id, aruco_id) -> alternativa
ultimas_respostas_cache = {}

# Estado global da sessão em memória
estado_sessao = {
    "captura_ativa": False,
    "turma_atual_id": 1,
    "avaliacao_atual_id": 1,
    "questao_atual_id": 1,
    "espelhar_camera": False,
    "camera_index": 1,        # 0 = Notebook | 1 = Celular (Vincular ao Windows)
    "mostrar_gabarito": False,
    "exibir_grafico": False
}


# ==============================================================================
# UTILITÁRIOS
# ==============================================================================
def limpar_cache_respostas(turma_id=None, questao_id=None):
    with cache_lock:
        if turma_id is None and questao_id is None:
            ultimas_respostas_cache.clear()
            return
        chaves_remover = [
            k for k in ultimas_respostas_cache
            if (turma_id is None or k[0] == turma_id)
            and (questao_id is None or k[1] == questao_id)
        ]
        for k in chaves_remover:
            ultimas_respostas_cache.pop(k, None)


def sanitizar_nome_arquivo(texto):
    normalizado = unicodedata.normalize("NFKD", texto or "turma")
    sem_acentos = normalizado.encode("ascii", "ignore").decode("ascii")
    limpo = re.sub(r"[^A-Za-z0-9_-]+", "_", sem_acentos).strip("_")
    return limpo or "turma"


def parse_int_opcional(valor):
    if valor is None or valor == "":
        return None
    return int(valor)


# ==============================================================================
# BANCO DE DADOS RELACIONAL LOCAL (SQLITE)
# ==============================================================================
def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _colunas_tabela(cur, tabela):
    cur.execute(f"PRAGMA table_info({tabela})")
    return {row["name"] for row in cur.fetchall()}


def _ddl_tabela(cur, tabela):
    cur.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (tabela,))
    row = cur.fetchone()
    return row["sql"] if row and row["sql"] else ""


def _migrar_banco_legado(conn):
    """Migra bancos criados em versões antigas para o schema atual preservando os dados."""
    cur = conn.cursor()
    hoje = datetime.now().strftime("%d/%m/%Y")

    cols_alunos = _colunas_tabela(cur, "alunos")
    ddl_alunos = _ddl_tabela(cur, "alunos")
    precisa_alunos = ("turma" in cols_alunos) or ("UNIQUE" not in ddl_alunos.upper())

    cols_aval = _colunas_tabela(cur, "avaliacoes")
    precisa_aval = (
        "criada_em" in cols_aval
        or "pacote_id" not in cols_aval
        or "modificado_em" not in cols_aval
        or "na_lixeira" not in cols_aval
    )

    ddl_questoes = _ddl_tabela(cur, "questoes")
    precisa_questoes = "ON DELETE CASCADE" not in ddl_questoes.upper()

    ddl_respostas = _ddl_tabela(cur, "respostas")
    precisa_respostas = "ON DELETE CASCADE" not in ddl_respostas.upper()

    if not (precisa_alunos or precisa_aval or precisa_questoes or precisa_respostas):
        return

    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    cur = conn.cursor()

    try:
        if precisa_alunos:
            cur.execute("SELECT id FROM turmas ORDER BY id ASC LIMIT 1")
            row_t = cur.fetchone()
            turma_padrao = row_t["id"] if row_t else 1

            cur.execute("""
                CREATE TABLE alunos_novo (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turma_id INTEGER NOT NULL,
                    aruco_id INTEGER NOT NULL CHECK (aruco_id BETWEEN 0 AND 49),
                    nome TEXT NOT NULL,
                    ativo INTEGER NOT NULL DEFAULT 1 CHECK (ativo IN (0, 1)),
                    UNIQUE (turma_id, aruco_id),
                    FOREIGN KEY (turma_id) REFERENCES turmas(id) ON DELETE CASCADE
                )
            """)
            if "turma" in cols_alunos:
                cur.execute("""
                    INSERT OR IGNORE INTO alunos_novo (id, turma_id, aruco_id, nome)
                    SELECT a.id,
                           COALESCE(a.turma_id, (SELECT t.id FROM turmas t WHERE t.nome = a.turma), ?),
                           COALESCE(a.aruco_id, a.id),
                           a.nome
                    FROM alunos a
                    WHERE COALESCE(a.aruco_id, a.id) BETWEEN 0 AND 49
                """, (turma_padrao,))
            else:
                cur.execute("""
                    INSERT OR IGNORE INTO alunos_novo (id, turma_id, aruco_id, nome)
                    SELECT id, COALESCE(turma_id, ?), COALESCE(aruco_id, id), nome
                    FROM alunos
                    WHERE COALESCE(aruco_id, id) BETWEEN 0 AND 49
                """, (turma_padrao,))
            cur.execute("DROP TABLE alunos")
            cur.execute("ALTER TABLE alunos_novo RENAME TO alunos")

        if precisa_aval:
            cur.execute("""
                CREATE TABLE avaliacoes_novo (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pacote_id INTEGER NULL,
                    titulo TEXT NOT NULL,
                    modificado_em TEXT NOT NULL,
                    na_lixeira INTEGER NOT NULL DEFAULT 0 CHECK (na_lixeira IN (0, 1)),
                    FOREIGN KEY (pacote_id) REFERENCES pacotes(id) ON DELETE SET NULL
                )
            """)
            cur.execute("SELECT * FROM avaliacoes")
            for row in cur.fetchall():
                d = dict(row)
                mod = d.get("modificado_em") or d.get("criada_em") or hoje
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(mod)):
                    ano, mes, dia = str(mod).split("-")
                    mod = f"{dia}/{mes}/{ano}"
                cur.execute(
                    """
                    INSERT INTO avaliacoes_novo (id, pacote_id, titulo, modificado_em, na_lixeira)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (d["id"], d.get("pacote_id"), d["titulo"], mod, int(d.get("na_lixeira") or 0))
                )
            cur.execute("DROP TABLE avaliacoes")
            cur.execute("ALTER TABLE avaliacoes_novo RENAME TO avaliacoes")

        if precisa_questoes:
            cur.execute("SELECT id FROM avaliacoes ORDER BY id ASC LIMIT 1")
            row_a = cur.fetchone()
            aval_padrao = row_a["id"] if row_a else None
            if aval_padrao is None:
                cur.execute(
                    "INSERT INTO avaliacoes (pacote_id, titulo, modificado_em, na_lixeira) VALUES (NULL, ?, ?, 0)",
                    ("Avaliação Migrada", hoje)
                )
                aval_padrao = cur.lastrowid

            cur.execute("""
                CREATE TABLE questoes_novo (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    avaliacao_id INTEGER NOT NULL,
                    enunciado TEXT NOT NULL,
                    alt_a TEXT DEFAULT '',
                    alt_b TEXT DEFAULT '',
                    alt_c TEXT DEFAULT '',
                    alt_d TEXT DEFAULT '',
                    gabarito TEXT NOT NULL CHECK (gabarito IN ('A', 'B', 'C', 'D')),
                    FOREIGN KEY (avaliacao_id) REFERENCES avaliacoes(id) ON DELETE CASCADE
                )
            """)
            cur.execute("SELECT * FROM questoes")
            for row in cur.fetchall():
                d = dict(row)
                cur.execute(
                    """
                    INSERT INTO questoes_novo (id, avaliacao_id, enunciado, alt_a, alt_b, alt_c, alt_d, gabarito)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d["id"],
                        d.get("avaliacao_id") if d.get("avaliacao_id") is not None else aval_padrao,
                        d["enunciado"],
                        d.get("alt_a") or "",
                        d.get("alt_b") or "",
                        d.get("alt_c") or "",
                        d.get("alt_d") or "",
                        d["gabarito"],
                    )
                )
            cur.execute("DROP TABLE questoes")
            cur.execute("ALTER TABLE questoes_novo RENAME TO questoes")

        if precisa_respostas:
            cur.execute("""
                CREATE TABLE respostas_novo (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    questao_id INTEGER NOT NULL,
                    aluno_id INTEGER NOT NULL,
                    alternativa TEXT NOT NULL CHECK (alternativa IN ('A', 'B', 'C', 'D')),
                    correta INTEGER NOT NULL CHECK (correta IN (0, 1)),
                    atualizado_em TEXT NOT NULL,
                    UNIQUE (questao_id, aluno_id),
                    FOREIGN KEY (questao_id) REFERENCES questoes(id) ON DELETE CASCADE,
                    FOREIGN KEY (aluno_id) REFERENCES alunos(id) ON DELETE CASCADE
                )
            """)
            cur.execute("""
                INSERT OR IGNORE INTO respostas_novo (id, questao_id, aluno_id, alternativa, correta, atualizado_em)
                SELECT r.id, r.questao_id, r.aluno_id, UPPER(r.alternativa), r.correta, r.atualizado_em
                FROM respostas r
                WHERE r.questao_id IN (SELECT id FROM questoes)
                  AND r.aluno_id IN (SELECT id FROM alunos)
                  AND UPPER(r.alternativa) IN ('A', 'B', 'C', 'D')
                  AND r.correta IN (0, 1)
            """)
            cur.execute("DROP TABLE respostas")
            cur.execute("ALTER TABLE respostas_novo RENAME TO respostas")

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def init_db():
    with db_lock:
        conn = get_db()
        try:
            cur = conn.cursor()

            with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
                cur.executescript(f.read())

            # Migração segura caso o banco já exista de versão anterior
            for col_sql in [
                "ALTER TABLE pacotes ADD COLUMN disciplina TEXT DEFAULT 'Matemática'",
                "ALTER TABLE pacotes ADD COLUMN nivel TEXT DEFAULT 'Ensino Fundamental'",
                "ALTER TABLE alunos ADD COLUMN ativo INTEGER NOT NULL DEFAULT 1"
            ]:
                try:
                    cur.execute(col_sql)
                except sqlite3.OperationalError:
                    pass

            _migrar_banco_legado(conn)
            cur = conn.cursor()

            # Dados iniciais de demonstração (usando IDs gerados dinamicamente)
            turma_1_id = None
            cur.execute("SELECT COUNT(*) FROM turmas")
            if cur.fetchone()[0] == 0:
                cur.execute("INSERT INTO turmas (nome, cor) VALUES (?, ?)", ("9º Ano A", "#2563eb"))
                turma_1_id = cur.lastrowid
                cur.execute("INSERT INTO turmas (nome, cor) VALUES (?, ?)", ("6º Ano B", "#16a34a"))
                turma_2_id = cur.lastrowid

                cur.executemany(
                    "INSERT INTO alunos (turma_id, aruco_id, nome) VALUES (?, ?, ?)",
                    [
                        (turma_1_id, 0, "Ana Clara Souza"),
                        (turma_1_id, 1, "Bruno Henrique Lima"),
                        (turma_1_id, 2, "Carlos Eduardo Alves"),
                        (turma_1_id, 3, "Daniela Martins"),
                        (turma_1_id, 4, "Eduardo Ferreira"),
                        (turma_2_id, 0, "Gabriel Santos"),
                        (turma_2_id, 1, "Helena Costa"),
                        (turma_2_id, 2, "Igor Oliveira"),
                    ]
                )
                estado_sessao["turma_atual_id"] = turma_1_id
            else:
                cur.execute("SELECT id FROM turmas ORDER BY id ASC LIMIT 1")
                row_t = cur.fetchone()
                turma_1_id = row_t["id"] if row_t else None

            pacote_1_id = None
            cur.execute("SELECT COUNT(*) FROM pacotes")
            if cur.fetchone()[0] == 0:
                cur.execute(
                    "INSERT INTO pacotes (nome, disciplina, nivel) VALUES (?, ?, ?)",
                    ("Matemática - 9º Ano", "Matemática", "9º Ano - Ensino Fundamental")
                )
                pacote_1_id = cur.lastrowid
                cur.execute(
                    "INSERT INTO pacotes (nome, disciplina, nivel) VALUES (?, ?, ?)",
                    ("Revisão Saresp", "Matemática", "Anos Finais")
                )
                if turma_1_id is not None:
                    cur.execute(
                        "INSERT OR IGNORE INTO pacote_turmas (pacote_id, turma_id) VALUES (?, ?)",
                        (pacote_1_id, turma_1_id)
                    )
            else:
                cur.execute("SELECT id FROM pacotes ORDER BY id ASC LIMIT 1")
                row_p = cur.fetchone()
                pacote_1_id = row_p["id"] if row_p else None

            cur.execute("SELECT COUNT(*) FROM avaliacoes")
            if cur.fetchone()[0] == 0:
                hoje = datetime.now().strftime("%d/%m/%Y")
                cur.execute(
                    "INSERT INTO avaliacoes (pacote_id, titulo, modificado_em) VALUES (?, ?, ?)",
                    (pacote_1_id, "Equações Polinomiais de 2º Grau", hoje)
                )
                aval_1_id = cur.lastrowid
                cur.executemany(
                    """INSERT INTO questoes (avaliacao_id, enunciado, alt_a, alt_b, alt_c, alt_d, gabarito)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    [
                        (aval_1_id, "Qual é o discriminante (Δ) da equação x² - 5x + 6 = 0?", "Δ = -1", "Δ = 1", "Δ = 25", "Δ = 49", "B"),
                        (aval_1_id, "Quais são as raízes reais da equação x² - 5x + 6 = 0?", "x' = 1 e x'' = 6", "x' = -2 e x'' = -3", "x' = 2 e x'' = 3", "x' = 0 e x'' = 5", "C"),
                    ]
                )
                estado_sessao["avaliacao_atual_id"] = aval_1_id

            conn.commit()
        finally:
            conn.close()


# ==============================================================================
# VISÃO COMPUTACIONAL (OPENCV + ARUCO DICT_4X4_50)
# ==============================================================================
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())


def calcular_alternativa(corners):
    x0, y0 = corners[0][0]
    x1, y1 = corners[0][1]
    angulo = math.degrees(math.atan2(y1 - y0, x1 - x0))
    if -45 <= angulo < 45:
        return "A"
    elif 45 <= angulo < 135:
        return "B"
    elif angulo >= 135 or angulo < -135:
        return "C"
    else:
        return "D"


def registrar_resposta_db(aruco_id, alternativa):
    if not estado_sessao["captura_ativa"]:
        return

    turma_id = estado_sessao["turma_atual_id"]
    questao_id = estado_sessao["questao_atual_id"]
    if turma_id is None or questao_id is None:
        return

    chave_cache = (turma_id, questao_id, aruco_id)
    with cache_lock:
        if ultimas_respostas_cache.get(chave_cache) == alternativa:
            return

    with db_lock:
        conn = get_db()
        cur = conn.cursor()

        cur.execute(
            "SELECT id FROM alunos WHERE turma_id = ? AND aruco_id = ? AND ativo = 1",
            (turma_id, aruco_id)
        )
        aluno = cur.fetchone()
        if not aluno:
            conn.close()
            return

        cur.execute("SELECT gabarito FROM questoes WHERE id = ?", (questao_id,))
        questao = cur.fetchone()
        if not questao:
            conn.close()
            return

        correta = 1 if alternativa == questao["gabarito"] else 0
        agora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cur.execute("""
            INSERT INTO respostas (questao_id, aluno_id, alternativa, correta, atualizado_em)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(questao_id, aluno_id) DO UPDATE SET
                alternativa = excluded.alternativa,
                correta = excluded.correta,
                atualizado_em = excluded.atualizado_em
        """, (questao_id, aluno["id"], alternativa, correta, agora))

        conn.commit()
        conn.close()

    with cache_lock:
        ultimas_respostas_cache[chave_cache] = alternativa


class CameraManager:
    """Gerencia uma única instância da câmera compartilhada entre múltiplos clientes HTTP."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._clientes = 0
        self._rodando = False
        self._thread = None
        self._ultimo_jpeg = None
        self._frame_seq = 0

    def _abrir_camera(self, indice):
        cap = cv2.VideoCapture(indice)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        return cap

    def _loop_captura(self):
        indice_ativo = estado_sessao["camera_index"]
        cap = self._abrir_camera(indice_ativo)
        try:
            while True:
                with self._lock:
                    if not self._rodando:
                        break

                if estado_sessao["camera_index"] != indice_ativo:
                    cap.release()
                    indice_ativo = estado_sessao["camera_index"]
                    cap = self._abrir_camera(indice_ativo)

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue

                if estado_sessao["espelhar_camera"]:
                    frame = cv2.flip(frame, 1)

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners, ids, _ = detector.detectMarkers(gray)

                if ids is not None:
                    cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                    for i, marker_id in enumerate(ids.flatten()):
                        alt = calcular_alternativa(corners[i])
                        registrar_resposta_db(int(marker_id), alt)

                        topo_x = int(corners[i][0][0][0])
                        topo_y = int(corners[i][0][0][1]) - 10
                        cor_texto = (0, 220, 0) if estado_sessao["captura_ativa"] else (0, 180, 255)
                        cv2.putText(
                            frame,
                            f"Cartao {marker_id:02d}: [{alt}]",
                            (max(10, topo_x), max(30, topo_y)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.85,
                            cor_texto,
                            2
                        )

                status_txt = (
                    f"CAPTURA ATIVA (CAM {indice_ativo})"
                    if estado_sessao["captura_ativa"]
                    else f"PREVIEW PAUSADO (CAM {indice_ativo})"
                )
                cor_banner = (22, 163, 74) if estado_sessao["captura_ativa"] else (51, 65, 85)
                cv2.rectangle(frame, (0, 0), (460, 38), cor_banner, -1)
                cv2.putText(frame, status_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

                ok, buffer = cv2.imencode(".jpg", frame)
                if ok:
                    with self._cond:
                        self._ultimo_jpeg = buffer.tobytes()
                        self._frame_seq += 1
                        self._cond.notify_all()
        finally:
            cap.release()
            with self._cond:
                self._rodando = False
                self._thread = None
                self._cond.notify_all()

    def gerar_frames(self):
        with self._lock:
            self._clientes += 1
            if not self._rodando:
                self._rodando = True
                self._thread = threading.Thread(target=self._loop_captura, daemon=True)
                self._thread.start()

        ultimo_enviado = -1
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(
                        lambda: self._frame_seq != ultimo_enviado or not self._rodando,
                        timeout=1.0
                    )
                    if not self._rodando and self._ultimo_jpeg is None:
                        break
                    if self._ultimo_jpeg is None or self._frame_seq == ultimo_enviado:
                        continue
                    dados_jpeg = self._ultimo_jpeg
                    ultimo_enviado = self._frame_seq

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + dados_jpeg + b"\r\n"
                )
        finally:
            with self._lock:
                self._clientes = max(0, self._clientes - 1)
                if self._clientes == 0:
                    self._rodando = False


camera_manager = CameraManager()


# ==============================================================================
# ROTAS WEB E API REST LOCAL
# ==============================================================================
@app.errorhandler(Exception)
def tratar_erro_api(erro):
    if request.path.startswith("/api/"):
        return jsonify({"erro": f"Erro interno no servidor: {erro}"}), 500
    raise erro


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/projetor")
def projetor():
    return render_template("projetor.html")


@app.route("/video_feed")
def video_feed():
    return Response(camera_manager.gerar_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/estado", methods=["GET"])
def obter_estado():
    tid = estado_sessao["turma_atual_id"]
    aid = estado_sessao["avaliacao_atual_id"]
    qid = estado_sessao["questao_atual_id"]

    with db_lock:
        conn = get_db()
        cur = conn.cursor()

        cur.execute("""
            SELECT t.*,
                   (SELECT COUNT(*) FROM alunos a WHERE a.turma_id = t.id AND a.ativo = 1) AS qtd_alunos,
                   (SELECT COUNT(*) FROM alunos a WHERE a.turma_id = t.id AND a.ativo = 0) AS qtd_arquivados
            FROM turmas t
            ORDER BY t.nome ASC
        """)
        turmas = [dict(r) for r in cur.fetchall()]
        if turmas:
            if not any(t["id"] == tid for t in turmas):
                tid = turmas[0]["id"]
                estado_sessao["turma_atual_id"] = tid
        else:
            tid = None
            estado_sessao["turma_atual_id"] = None

        # Pacotes + contagem de conjuntos + lista de turmas atribuídas
        cur.execute("""
            SELECT p.*,
                   (SELECT COUNT(*) FROM avaliacoes av WHERE av.pacote_id = p.id AND av.na_lixeira = 0) AS qtd_conjuntos
            FROM pacotes p
            ORDER BY p.nome ASC
        """)
        pacotes = []
        for row in cur.fetchall():
            p_dict = dict(row)
            cur.execute("SELECT turma_id FROM pacote_turmas WHERE pacote_id = ?", (p_dict["id"],))
            p_dict["turmas_atribuidas"] = [r["turma_id"] for r in cur.fetchall()]
            pacotes.append(p_dict)

        cur.execute("""
            SELECT av.*, p.nome AS pacote_nome,
                   (SELECT COUNT(*) FROM questoes q WHERE q.avaliacao_id = av.id) AS qtd_questoes
            FROM avaliacoes av
            LEFT JOIN pacotes p ON p.id = av.pacote_id
            ORDER BY av.id DESC
        """)
        todas_avaliacoes = [dict(r) for r in cur.fetchall()]
        avaliacoes_ativas = [a for a in todas_avaliacoes if a["na_lixeira"] == 0]

        if avaliacoes_ativas:
            if not any(a["id"] == aid for a in avaliacoes_ativas):
                aid = avaliacoes_ativas[0]["id"]
                estado_sessao["avaliacao_atual_id"] = aid
        else:
            aid = None
            estado_sessao["avaliacao_atual_id"] = None

        if aid is not None:
            cur.execute(
                "SELECT * FROM questoes WHERE avaliacao_id = ? ORDER BY id ASC",
                (aid,)
            )
            questoes_atual = [dict(r) for r in cur.fetchall()]
        else:
            questoes_atual = []

        if questoes_atual:
            if not any(q["id"] == qid for q in questoes_atual):
                qid = questoes_atual[0]["id"]
                estado_sessao["questao_atual_id"] = qid
        else:
            qid = None
            estado_sessao["questao_atual_id"] = None

        questao_atual = next((q for q in questoes_atual if q["id"] == qid), None)

        if tid is not None:
            cur.execute("""
                SELECT a.id, a.aruco_id, a.nome, a.ativo, r.alternativa, r.correta
                FROM alunos a
                LEFT JOIN respostas r ON a.id = r.aluno_id AND r.questao_id = ?
                WHERE a.turma_id = ? AND a.ativo = 1
                ORDER BY a.aruco_id ASC
            """, (qid, tid))
            alunos_atual = [dict(r) for r in cur.fetchall()]

            cur.execute("""
                SELECT a.id, a.aruco_id, a.nome, a.ativo, r.alternativa, r.correta
                FROM alunos a
                LEFT JOIN respostas r ON a.id = r.aluno_id AND r.questao_id = ?
                WHERE a.turma_id = ? AND a.ativo = 0
                ORDER BY a.aruco_id ASC
            """, (qid, tid))
            alunos_arquivados = [dict(r) for r in cur.fetchall()]

            cur.execute("""
                SELECT r.aluno_id, r.questao_id, r.alternativa, r.correta
                FROM respostas r
                JOIN alunos a ON a.id = r.aluno_id
                WHERE a.turma_id = ?
            """, (tid,))
            matriz_respostas = [dict(r) for r in cur.fetchall()]
        else:
            alunos_atual = []
            alunos_arquivados = []
            matriz_respostas = []

        conn.close()

    contagem = {"A": 0, "B": 0, "C": 0, "D": 0}
    respondidos = 0
    acertos = 0
    for al in alunos_atual:
        if al["alternativa"] in contagem:
            contagem[al["alternativa"]] += 1
            respondidos += 1
            if al["correta"] == 1:
                acertos += 1

    return jsonify({
        "sessao": estado_sessao,
        "turmas": turmas,
        "pacotes": pacotes,
        "todas_avaliacoes": todas_avaliacoes,
        "avaliacoes_ativas": avaliacoes_ativas,
        "questoes": questoes_atual,
        "questao_atual": questao_atual,
        "alunos": alunos_atual,
        "alunos_arquivados": alunos_arquivados,
        "matriz_respostas": matriz_respostas,
        "resumo": {
            "total_alunos": len(alunos_atual),
            "respondidos": respondidos,
            "acertos": acertos,
            "contagem": contagem
        }
    })


@app.route("/api/sessao", methods=["POST"])
def atualizar_sessao():
    dados = request.json or {}
    for chave in ["captura_ativa", "espelhar_camera", "mostrar_gabarito", "exibir_grafico"]:
        if chave in dados:
            estado_sessao[chave] = bool(dados[chave])

    for chave in ["turma_atual_id", "avaliacao_atual_id", "questao_atual_id", "camera_index"]:
        if chave in dados:
            try:
                valor = parse_int_opcional(dados[chave])
            except (TypeError, ValueError):
                return jsonify({"erro": f"Valor inválido para {chave}."}), 400
            if chave == "camera_index" and (valor is None or valor < 0):
                return jsonify({"erro": "Índice de câmera inválido."}), 400
            estado_sessao[chave] = valor

    # Ao trocar de avaliação sem informar questão explícita, sincroniza a primeira questão (ou None)
    if "avaliacao_atual_id" in dados and "questao_atual_id" not in dados:
        aid = estado_sessao["avaliacao_atual_id"]
        if aid is not None:
            with db_lock:
                conn = get_db()
                cur = conn.cursor()
                cur.execute(
                    "SELECT id FROM questoes WHERE avaliacao_id = ? ORDER BY id ASC LIMIT 1",
                    (aid,)
                )
                primeira = cur.fetchone()
                conn.close()
            estado_sessao["questao_atual_id"] = primeira["id"] if primeira else None
        else:
            estado_sessao["questao_atual_id"] = None

    return jsonify({"ok": True})


@app.route("/api/turmas", methods=["POST"])
def criar_turma():
    dados = request.json or {}
    nome = (dados.get("nome") or "").strip()
    cor = (dados.get("cor") or "#2563eb").strip() or "#2563eb"
    if not nome:
        return jsonify({"erro": "Informe o nome da turma."}), 400
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        try:
            cur.execute("INSERT INTO turmas (nome, cor) VALUES (?, ?)", (nome, cor))
            novo_tid = cur.lastrowid
            estado_sessao["turma_atual_id"] = novo_tid
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Já existe uma turma com esse nome."}), 400
        conn.close()
    return jsonify({"ok": True, "id": novo_tid})


@app.route("/api/turmas/<int:tid>/alunos", methods=["GET"])
def listar_alunos_turma(tid):
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, nome, cor FROM turmas WHERE id = ?", (tid,))
        turma = cur.fetchone()
        if not turma:
            conn.close()
            return jsonify({"erro": "Turma não encontrada."}), 404

        cur.execute(
            "SELECT id, turma_id, aruco_id, nome, ativo FROM alunos WHERE turma_id = ? ORDER BY ativo DESC, aruco_id ASC",
            (tid,)
        )
        alunos = [dict(r) for r in cur.fetchall()]
        conn.close()

    usados = {a["aruco_id"] for a in alunos}
    proximo_id = next((i for i in range(50) if i not in usados), 49)
    return jsonify({
        "turma": dict(turma),
        "alunos": alunos,
        "proximo_aruco_id": proximo_id
    })


@app.route("/api/turmas/<int:tid>/alunos/reativar_todos", methods=["POST"])
def reativar_todos_alunos_turma(tid):
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("UPDATE alunos SET ativo = 1 WHERE turma_id = ?", (tid,))
        afetados = cur.rowcount
        conn.commit()
        conn.close()

    limpar_cache_respostas(turma_id=tid)
    return jsonify({"ok": True, "reativados": afetados})


@app.route("/api/alunos/<int:aluno_id>/status", methods=["POST"])
def alterar_status_aluno(aluno_id):
    dados = request.json or {}
    novo_ativo = 1 if dados.get("ativo", True) else 0
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT turma_id FROM alunos WHERE id = ?", (aluno_id,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return jsonify({"erro": "Estudante não encontrado."}), 404
        tid = row["turma_id"]
        cur.execute("UPDATE alunos SET ativo = ? WHERE id = ?", (novo_ativo, aluno_id))
        conn.commit()
        conn.close()

    limpar_cache_respostas(turma_id=tid)
    return jsonify({"ok": True, "ativo": novo_ativo})


@app.route("/api/alunos/lote", methods=["POST"])
def cadastrar_alunos_lote():
    dados = request.json or {}
    try:
        tid = parse_int_opcional(dados.get("turma_id"))
        if tid is None:
            tid = estado_sessao["turma_atual_id"]
    except (TypeError, ValueError):
        return jsonify({"erro": "Turma de destino inválida."}), 400

    if tid is None:
        return jsonify({"erro": "Crie ou selecione uma turma antes de cadastrar alunos."}), 400

    texto = (dados.get("lista") or "").strip()
    try:
        inicio_id = int(dados.get("inicio_id", 0))
    except (TypeError, ValueError):
        return jsonify({"erro": "Informe um número inicial válido (0 a 49)."}), 400

    linhas = [l.strip() for l in texto.splitlines() if l.strip()]
    if not linhas:
        return jsonify({"erro": "Cole ao menos um nome de estudante."}), 400
    if inicio_id < 0 or inicio_id + len(linhas) > 50:
        return jsonify({"erro": "O dicionário DICT_4X4_50 suporta IDs de 0 a 49."}), 400

    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, nome FROM turmas WHERE id = ?", (tid,))
        turma_row = cur.fetchone()
        if not turma_row:
            conn.close()
            return jsonify({"erro": "Turma de destino não encontrada."}), 404

        for idx, nome in enumerate(linhas):
            cur.execute(
                """
                INSERT INTO alunos (turma_id, aruco_id, nome, ativo) VALUES (?, ?, ?, 1)
                ON CONFLICT(turma_id, aruco_id) DO UPDATE SET nome = excluded.nome, ativo = 1
                """,
                (tid, inicio_id + idx, nome)
            )
        conn.commit()
        conn.close()

    limpar_cache_respostas(turma_id=tid)
    return jsonify({"ok": True, "inseridos": len(linhas), "turma_id": tid, "turma_nome": turma_row["nome"]})


@app.route("/api/alunos/<int:aluno_id>", methods=["DELETE"])
def excluir_aluno(aluno_id):
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT turma_id FROM alunos WHERE id = ?", (aluno_id,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return jsonify({"erro": "Estudante não encontrado."}), 404
        tid = row["turma_id"]
        cur.execute("DELETE FROM alunos WHERE id = ?", (aluno_id,))
        conn.commit()
        conn.close()

    limpar_cache_respostas(turma_id=tid)
    return jsonify({"ok": True})


@app.route("/api/alunos/<int:aluno_id>/mover", methods=["POST"])
def mover_aluno_turma(aluno_id):
    dados = request.json or {}
    try:
        nova_turma_id = parse_int_opcional(dados.get("turma_id"))
    except (TypeError, ValueError):
        return jsonify({"erro": "Turma de destino inválida."}), 400

    if nova_turma_id is None:
        return jsonify({"erro": "Selecione a turma de destino."}), 400

    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, turma_id, aruco_id FROM alunos WHERE id = ?", (aluno_id,))
        aluno = cur.fetchone()
        if not aluno:
            conn.close()
            return jsonify({"erro": "Estudante não encontrado."}), 404

        turma_origem = aluno["turma_id"]
        if turma_origem == nova_turma_id:
            conn.close()
            return jsonify({"ok": True, "aruco_id": aluno["aruco_id"]})

        cur.execute("SELECT id FROM turmas WHERE id = ?", (nova_turma_id,))
        if not cur.fetchone():
            conn.close()
            return jsonify({"erro": "Turma de destino não encontrada."}), 404

        cur.execute("SELECT aruco_id FROM alunos WHERE turma_id = ?", (nova_turma_id,))
        usados = {r["aruco_id"] for r in cur.fetchall()}

        novo_aruco = aluno["aruco_id"]
        if novo_aruco in usados:
            novo_aruco = next((i for i in range(50) if i not in usados), None)
            if novo_aruco is None:
                conn.close()
                return jsonify({"erro": "A turma de destino já atingiu o limite de 50 cartões ArUco (0 a 49)."}), 400

        cur.execute(
            "UPDATE alunos SET turma_id = ?, aruco_id = ? WHERE id = ?",
            (nova_turma_id, novo_aruco, aluno_id)
        )
        conn.commit()
        conn.close()

    limpar_cache_respostas(turma_id=turma_origem)
    limpar_cache_respostas(turma_id=nova_turma_id)
    return jsonify({"ok": True, "aruco_id": novo_aruco})


# --- GESTÃO COMPLETA DE PACOTES (CRIAR, EDITAR, ATRIBUIR, EXCLUIR) ---
@app.route("/api/pacotes", methods=["POST"])
def criar_pacote():
    dados = request.json or {}
    nome = (dados.get("nome") or "").strip()
    disciplina = (dados.get("disciplina") or "Matemática").strip() or "Matemática"
    nivel = (dados.get("nivel") or "Ensino Fundamental").strip() or "Ensino Fundamental"
    if not nome:
        return jsonify({"erro": "Informe o nome do pacote."}), 400

    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        try:
            cur.execute(
                "INSERT INTO pacotes (nome, disciplina, nivel) VALUES (?, ?, ?)",
                (nome, disciplina, nivel)
            )
            novo_id = cur.lastrowid
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Já existe um pacote com esse nome."}), 400
        conn.close()
    return jsonify({"ok": True, "id": novo_id})


@app.route("/api/pacotes/<int:pid>", methods=["PUT"])
def editar_pacote(pid):
    dados = request.json or {}
    nome = (dados.get("nome") or "").strip()
    disciplina = (dados.get("disciplina") or "").strip() or "Matemática"
    nivel = (dados.get("nivel") or "").strip() or "Ensino Fundamental"
    if not nome:
        return jsonify({"erro": "O nome do pacote não pode ficar vazio."}), 400

    with db_lock:
        conn = get_db()
        try:
            conn.execute(
                "UPDATE pacotes SET nome = ?, disciplina = ?, nivel = ? WHERE id = ?",
                (nome, disciplina, nivel, pid)
            )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Já existe outro pacote com esse nome."}), 400
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/pacotes/<int:pid>", methods=["DELETE"])
def excluir_pacote(pid):
    with db_lock:
        conn = get_db()
        conn.execute("DELETE FROM pacotes WHERE id = ?", (pid,))
        conn.commit()
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/pacotes/<int:pid>/atribuir", methods=["POST"])
def atribuir_pacote_turmas(pid):
    dados = request.json or {}
    try:
        turma_ids = [int(tid) for tid in dados.get("turma_ids", [])]
    except (TypeError, ValueError):
        return jsonify({"erro": "Lista de turmas inválida."}), 400

    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        try:
            cur.execute("DELETE FROM pacote_turmas WHERE pacote_id = ?", (pid,))
            for tid in turma_ids:
                cur.execute(
                    "INSERT OR IGNORE INTO pacote_turmas (pacote_id, turma_id) VALUES (?, ?)",
                    (pid, tid)
                )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Pacote ou turma não encontrado."}), 400
        conn.close()
    return jsonify({"ok": True})


# --- CONJUNTOS E QUESTÕES ---
@app.route("/api/avaliacoes", methods=["POST"])
def criar_avaliacao():
    dados = request.json or {}
    titulo = (dados.get("titulo") or "").strip()
    try:
        pacote_id = parse_int_opcional(dados.get("pacote_id"))
    except (TypeError, ValueError):
        return jsonify({"erro": "Pacote inválido."}), 400
    if not titulo:
        return jsonify({"erro": "Informe o título do conjunto."}), 400

    hoje = datetime.now().strftime("%d/%m/%Y")
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        try:
            cur.execute(
                "INSERT INTO avaliacoes (pacote_id, titulo, modificado_em) VALUES (?, ?, ?)",
                (pacote_id, titulo, hoje)
            )
            estado_sessao["avaliacao_atual_id"] = cur.lastrowid
            estado_sessao["questao_atual_id"] = None
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Pacote selecionado não existe."}), 400
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/avaliacoes/<int:aid>/mover", methods=["POST"])
def mover_avaliacao(aid):
    dados = request.json or {}
    try:
        pacote_id = parse_int_opcional(dados.get("pacote_id"))
    except (TypeError, ValueError):
        return jsonify({"erro": "Pacote inválido."}), 400

    hoje = datetime.now().strftime("%d/%m/%Y")
    with db_lock:
        conn = get_db()
        try:
            conn.execute(
                "UPDATE avaliacoes SET pacote_id = ?, modificado_em = ? WHERE id = ?",
                (pacote_id, hoje, aid)
            )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Pacote selecionado não existe."}), 400
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/avaliacoes/<int:aid>/duplicar", methods=["POST"])
def duplicar_avaliacao(aid):
    hoje = datetime.now().strftime("%d/%m/%Y")
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT * FROM avaliacoes WHERE id = ?", (aid,))
        orig = cur.fetchone()
        if not orig:
            conn.close()
            return jsonify({"erro": "Conjunto não encontrado."}), 404

        cur.execute(
            "INSERT INTO avaliacoes (pacote_id, titulo, modificado_em, na_lixeira) VALUES (?, ?, ?, 0)",
            (orig["pacote_id"], f"{orig['titulo']} (Cópia)", hoje)
        )
        novo_aid = cur.lastrowid

        cur.execute("SELECT * FROM questoes WHERE avaliacao_id = ? ORDER BY id ASC", (aid,))
        for q in cur.fetchall():
            cur.execute(
                """INSERT INTO questoes (avaliacao_id, enunciado, alt_a, alt_b, alt_c, alt_d, gabarito)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (novo_aid, q["enunciado"], q["alt_a"], q["alt_b"], q["alt_c"], q["alt_d"], q["gabarito"])
            )
        conn.commit()
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/avaliacoes/<int:aid>/lixeira", methods=["POST"])
def alternar_lixeira_avaliacao(aid):
    dados = request.json or {}
    estado_lixeira = 1 if dados.get("na_lixeira", True) else 0
    with db_lock:
        conn = get_db()
        conn.execute("UPDATE avaliacoes SET na_lixeira = ? WHERE id = ?", (estado_lixeira, aid))
        conn.commit()
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/avaliacoes/<int:aid>/jogar", methods=["POST"])
def jogar_agora(aid):
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id FROM questoes WHERE avaliacao_id = ? ORDER BY id ASC LIMIT 1", (aid,))
        primeira_q = cur.fetchone()
        conn.close()

    estado_sessao["avaliacao_atual_id"] = aid
    estado_sessao["questao_atual_id"] = primeira_q["id"] if primeira_q else None
    return jsonify({"ok": True})


@app.route("/api/avaliacoes/<int:aid>/questoes", methods=["GET"])
def listar_questoes_avaliacao(aid):
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, titulo FROM avaliacoes WHERE id = ?", (aid,))
        av = cur.fetchone()
        if not av:
            conn.close()
            return jsonify({"erro": "Conjunto não encontrado."}), 404
        cur.execute(
            "SELECT * FROM questoes WHERE avaliacao_id = ? ORDER BY id ASC",
            (aid,)
        )
        questoes = [dict(r) for r in cur.fetchall()]
        conn.close()
    return jsonify({"avaliacao": dict(av), "questoes": questoes})


@app.route("/api/questoes", methods=["POST"])
def criar_questao():
    dados = request.json or {}
    try:
        aid = parse_int_opcional(dados.get("avaliacao_id"))
        if aid is None:
            aid = estado_sessao["avaliacao_atual_id"]
    except (TypeError, ValueError):
        return jsonify({"erro": "Conjunto de destino inválido."}), 400

    if aid is None:
        return jsonify({"erro": "Crie ou selecione um conjunto antes de adicionar questões."}), 400

    enunciado = (dados.get("enunciado") or "").strip()
    gabarito = (dados.get("gabarito") or "").strip().upper()
    if not enunciado or gabarito not in ("A", "B", "C", "D"):
        return jsonify({"erro": "Preencha o enunciado e o gabarito (A, B, C ou D)."}), 400

    hoje = datetime.now().strftime("%d/%m/%Y")
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        try:
            cur.execute(
                """INSERT INTO questoes (avaliacao_id, enunciado, alt_a, alt_b, alt_c, alt_d, gabarito)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (aid, enunciado, dados.get("alt_a", ""), dados.get("alt_b", ""),
                 dados.get("alt_c", ""), dados.get("alt_d", ""), gabarito)
            )
            estado_sessao["avaliacao_atual_id"] = aid
            estado_sessao["questao_atual_id"] = cur.lastrowid
            cur.execute("UPDATE avaliacoes SET modificado_em = ? WHERE id = ?", (hoje, aid))
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Conjunto de destino não encontrado."}), 400
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/questoes/<int:qid>", methods=["PUT"])
def editar_questao(qid):
    dados = request.json or {}
    enunciado = (dados.get("enunciado") or "").strip()
    gabarito = (dados.get("gabarito") or "").strip().upper()
    if not enunciado or gabarito not in ("A", "B", "C", "D"):
        return jsonify({"erro": "Preencha o enunciado e o gabarito (A, B, C ou D)."}), 400

    try:
        novo_aid = parse_int_opcional(dados.get("avaliacao_id"))
    except (TypeError, ValueError):
        return jsonify({"erro": "Conjunto de destino inválido."}), 400

    hoje = datetime.now().strftime("%d/%m/%Y")
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, avaliacao_id FROM questoes WHERE id = ?", (qid,))
        atual = cur.fetchone()
        if not atual:
            conn.close()
            return jsonify({"erro": "Questão não encontrada."}), 404

        aid_origem = atual["avaliacao_id"]
        aid_destino = novo_aid if novo_aid is not None else aid_origem

        try:
            cur.execute(
                """
                UPDATE questoes
                SET avaliacao_id = ?, enunciado = ?, alt_a = ?, alt_b = ?, alt_c = ?, alt_d = ?, gabarito = ?
                WHERE id = ?
                """,
                (
                    aid_destino,
                    enunciado,
                    dados.get("alt_a", ""),
                    dados.get("alt_b", ""),
                    dados.get("alt_c", ""),
                    dados.get("alt_d", ""),
                    gabarito,
                    qid,
                )
            )
            # Recalcula acertos das respostas já registradas caso o gabarito tenha mudado
            cur.execute(
                """
                UPDATE respostas
                SET correta = CASE WHEN alternativa = ? THEN 1 ELSE 0 END
                WHERE questao_id = ?
                """,
                (gabarito, qid)
            )
            cur.execute("UPDATE avaliacoes SET modificado_em = ? WHERE id = ?", (hoje, aid_destino))
            if aid_destino != aid_origem:
                cur.execute("UPDATE avaliacoes SET modificado_em = ? WHERE id = ?", (hoje, aid_origem))
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"erro": "Conjunto de destino não encontrado."}), 400
        conn.close()

    limpar_cache_respostas(questao_id=qid)
    return jsonify({"ok": True})


@app.route("/api/questoes/<int:qid>", methods=["DELETE"])
def excluir_questao(qid):
    hoje = datetime.now().strftime("%d/%m/%Y")
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT id, avaliacao_id FROM questoes WHERE id = ?", (qid,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return jsonify({"erro": "Questão não encontrada."}), 404

        aid = row["avaliacao_id"]
        cur.execute("DELETE FROM questoes WHERE id = ?", (qid,))
        cur.execute("UPDATE avaliacoes SET modificado_em = ? WHERE id = ?", (hoje, aid))

        if estado_sessao["questao_atual_id"] == qid:
            cur.execute("SELECT id FROM questoes WHERE avaliacao_id = ? ORDER BY id ASC LIMIT 1", (aid,))
            proxima = cur.fetchone()
            estado_sessao["questao_atual_id"] = proxima["id"] if proxima else None

        conn.commit()
        conn.close()

    limpar_cache_respostas(questao_id=qid)
    return jsonify({"ok": True})


@app.route("/api/limpar_respostas", methods=["POST"])
def limpar_respostas():
    tid = estado_sessao["turma_atual_id"]
    qid = estado_sessao["questao_atual_id"]
    if tid is None or qid is None:
        return jsonify({"ok": True})

    with db_lock:
        conn = get_db()
        conn.execute("""
            DELETE FROM respostas
            WHERE questao_id = ? AND aluno_id IN (SELECT id FROM alunos WHERE turma_id = ?)
        """, (qid, tid))
        conn.commit()
        conn.close()

    limpar_cache_respostas(turma_id=tid, questao_id=qid)
    return jsonify({"ok": True})


@app.route("/exportar_scoresheet")
def exportar_scoresheet():
    tid = estado_sessao["turma_atual_id"]
    aid = estado_sessao["avaliacao_atual_id"]
    if tid is None:
        return jsonify({"erro": "Nenhuma turma selecionada."}), 404

    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT nome FROM turmas WHERE id = ?", (tid,))
        turma_row = cur.fetchone()
        if not turma_row:
            conn.close()
            return jsonify({"erro": "Turma não encontrada."}), 404
        turma_nome = turma_row["nome"]

        if aid is not None:
            cur.execute("SELECT id, enunciado, gabarito FROM questoes WHERE avaliacao_id = ? ORDER BY id", (aid,))
            questoes = cur.fetchall()
        else:
            questoes = []

        incluir_arquivados = request.args.get("incluir_arquivados", "0") == "1"
        if incluir_arquivados:
            cur.execute("SELECT id, aruco_id, nome, ativo FROM alunos WHERE turma_id = ? ORDER BY aruco_id", (tid,))
        else:
            cur.execute("SELECT id, aruco_id, nome, ativo FROM alunos WHERE turma_id = ? AND ativo = 1 ORDER BY aruco_id", (tid,))
        alunos = cur.fetchall()

        cur.execute("""
            SELECT r.aluno_id, r.questao_id, r.alternativa, r.correta
            FROM respostas r
            JOIN alunos a ON a.id = r.aluno_id
            WHERE a.turma_id = ?
        """, (tid,))
        resps = {(r["aluno_id"], r["questao_id"]): r for r in cur.fetchall()}
        conn.close()

    output = io.StringIO()
    writer = csv.writer(output, delimiter=";")
    cabecalho = ["Cartão ArUco", "Estudante", "Acertos", "Total Questões", "Percentual (%)"] + [
        f"Q{idx+1} (Gab: {q['gabarito']})" for idx, q in enumerate(questoes)
    ]
    writer.writerow(cabecalho)

    total_q = len(questoes)
    for al in alunos:
        acertos = 0
        respondidas = 0
        cols_q = []
        for q in questoes:
            r = resps.get((al["id"], q["id"]))
            if r:
                respondidas += 1
                if r["correta"] == 1:
                    acertos += 1
                cols_q.append(f"{r['alternativa']} ({'OK' if r['correta'] else 'X'})")
            else:
                cols_q.append("-")
        pct = "Abs." if (respondidas == 0 or total_q == 0) else f"{round((acertos / total_q) * 100)}%"
        writer.writerow([f"{al['aruco_id']:02d}", al["nome"], acertos, total_q, pct] + cols_q)

    nome_arquivo = f"scoresheet_{sanitizar_nome_arquivo(turma_nome)}.csv"
    return Response(
        output.getvalue().encode("utf-8-sig"),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{nome_arquivo}"'}
    )

# ==============================================================================
# MÓDULO DE RELATÓRIOS DE DESEMPENHO E EVOLUÇÃO (TURMA E INDIVIDUAL)
# ==============================================================================
@app.route("/relatorios")
def relatorios():
    return render_template("relatorios.html")


@app.route("/api/relatorios", methods=["GET"])
def api_relatorios():
    try:
        tid = parse_int_opcional(request.args.get("turma_id"))
        if tid is None:
            tid = estado_sessao["turma_atual_id"]
        dias = parse_int_opcional(request.args.get("dias")) or 0
    except (TypeError, ValueError):
        return jsonify({"erro": "Parâmetros de filtro inválidos."}), 400

    with db_lock:
        conn = get_db()
        cur = conn.cursor()

        cur.execute("SELECT * FROM turmas ORDER BY nome ASC")
        turmas = [dict(r) for r in cur.fetchall()]
        if turmas and (tid is None or not any(t["id"] == tid for t in turmas)):
            tid = turmas[0]["id"]

        if tid is not None:
            cur.execute("SELECT id, aruco_id, nome, ativo FROM alunos WHERE turma_id = ? ORDER BY aruco_id ASC", (tid,))
            alunos = [dict(r) for r in cur.fetchall()]
        else:
            alunos = []

        # Busca todas as respostas da turma dentro do filtro temporal
        filtro_data = ""
        params = [tid]
        if dias > 0:
            filtro_data = "AND date(r.atualizado_em) >= date('now', 'localtime', ?)"
            params.append(f"-{dias} days")

        cur.execute(f"""
            SELECT r.aluno_id, r.questao_id, r.alternativa, r.correta, r.atualizado_em,
                   q.avaliacao_id, q.enunciado, q.gabarito,
                   av.titulo AS avaliacao_titulo
            FROM respostas r
            JOIN alunos a ON a.id = r.aluno_id
            JOIN questoes q ON q.id = r.questao_id
            JOIN avaliacoes av ON av.id = q.avaliacao_id
            WHERE a.turma_id = ? AND av.na_lixeira = 0 {filtro_data}
            ORDER BY r.atualizado_em ASC
        """, params)
        respostas_raw = [dict(r) for r in cur.fetchall()]

        # Mapeia questões dos conjuntos que tiveram participação no período
        av_ids = sorted(set(r["avaliacao_id"] for r in respostas_raw))
        questoes_por_av = {}
        for aid in av_ids:
            cur.execute("SELECT id, enunciado, gabarito FROM questoes WHERE avaliacao_id = ? ORDER BY id ASC", (aid,))
            questoes_por_av[aid] = [dict(q) for q in cur.fetchall()]

        conn.close()

    # 1. Consolidação por Conjunto Aplicado (ordenado cronologicamente)
    conjuntos_relatorio = []
    for aid in av_ids:
        resps_av = [r for r in respostas_raw if r["avaliacao_id"] == aid]
        titulo = resps_av[0]["avaliacao_titulo"]
        data_primeira = min(r["atualizado_em"] for r in resps_av)
        data_ultima = max(r["atualizado_em"] for r in resps_av)

        participantes_ids = set(r["aluno_id"] for r in resps_av)
        acertos_av = sum(1 for r in resps_av if r["correta"] == 1)
        media_av = round((acertos_av / len(resps_av)) * 100, 1) if resps_av else 0.0

        # Detalhamento questão a questão
        detalhes_questoes = []
        for idx, q in enumerate(questoes_por_av.get(aid, [])):
            resps_q = [r for r in resps_av if r["questao_id"] == q["id"]]
            dist = {"A": 0, "B": 0, "C": 0, "D": 0}
            acertos_q = 0
            for rq in resps_q:
                if rq["alternativa"] in dist:
                    dist[rq["alternativa"]] += 1
                if rq["correta"] == 1:
                    acertos_q += 1
            pct_q = round((acertos_q / len(resps_q)) * 100, 1) if resps_q else None
            detalhes_questoes.append({
                "numero": idx + 1,
                "questao_id": q["id"],
                "enunciado": q["enunciado"],
                "gabarito": q["gabarito"],
                "respondidas": len(resps_q),
                "acertos": acertos_q,
                "pct_acerto": pct_q,
                "distribuicao": dist
            })

        # Formata data curta para rótulo do gráfico
        try:
            dt_obj = datetime.strptime(data_ultima, "%Y-%m-%d %H:%M:%S")
            data_curta = dt_obj.strftime("%d/%m")
            data_fmt = dt_obj.strftime("%d/%m/%Y %H:%M")
        except ValueError:
            data_curta = data_ultima[:10]
            data_fmt = data_ultima

        conjuntos_relatorio.append({
            "avaliacao_id": aid,
            "titulo": titulo,
            "ordenacao": data_primeira,
            "data_curta": data_curta,
            "data_formatada": data_fmt,
            "media_turma": media_av,
            "participantes": len(participantes_ids),
            "total_alunos": len(alunos),
            "total_questoes": len(questoes_por_av.get(aid, [])),
            "questoes": detalhes_questoes
        })

    conjuntos_relatorio.sort(key=lambda x: x["ordenacao"])

    # 2. Métricas Gerais da Turma e Tendência
    total_resps_turma = len(respostas_raw)
    total_acertos_turma = sum(1 for r in respostas_raw if r["correta"] == 1)
    media_geral_turma = round((total_acertos_turma / total_resps_turma) * 100, 1) if total_resps_turma else 0.0

    tendencia_turma = 0.0
    if len(conjuntos_relatorio) >= 2:
        tendencia_turma = round(conjuntos_relatorio[-1]["media_turma"] - conjuntos_relatorio[0]["media_turma"], 1)

    taxa_participacao = 0.0
    if conjuntos_relatorio and alunos:
        soma_part = sum((c["participantes"] / len(alunos)) * 100 for c in conjuntos_relatorio)
        taxa_participacao = round(soma_part / len(conjuntos_relatorio), 1)

    # 3. Evolução Individual por Estudante
    relatorio_alunos = []
    for al in alunos:
        resps_al = [r for r in respostas_raw if r["aluno_id"] == al["id"]]
        acertos_al = sum(1 for r in resps_al if r["correta"] == 1)
        pct_geral_al = round((acertos_al / len(resps_al)) * 100, 1) if resps_al else None

        serie_individual = []
        conjuntos_presentes = 0
        for c in conjuntos_relatorio:
            resps_al_av = [r for r in resps_al if r["avaliacao_id"] == c["avaliacao_id"]]
            if resps_al_av:
                conjuntos_presentes += 1
                ac_av = sum(1 for r in resps_al_av if r["correta"] == 1)
                pct_av = round((ac_av / len(resps_al_av)) * 100, 1)
            else:
                ac_av = 0
                pct_av = None

            serie_individual.append({
                "avaliacao_id": c["avaliacao_id"],
                "titulo": c["titulo"],
                "data_curta": c["data_curta"],
                "data_formatada": c["data_formatada"],
                "pct_aluno": pct_av,
                "pct_turma": c["media_turma"],
                "acertos": ac_av,
                "respondidas": len(resps_al_av)
            })

        # Tendência individual (último conjunto respondido menos o primeiro respondido)
        pontos_validos = [p["pct_aluno"] for p in serie_individual if p["pct_aluno"] is not None]
        tendencia_al = round(pontos_validos[-1] - pontos_validos[0], 1) if len(pontos_validos) >= 2 else 0.0
        dif_turma = round(pct_geral_al - media_geral_turma, 1) if pct_geral_al is not None else None

        historico_itens = []
        for r in reversed(resps_al):
            historico_itens.append({
                "data": r["atualizado_em"][:16],
                "avaliacao": r["avaliacao_titulo"],
                "enunciado": r["enunciado"],
                "alternativa": r["alternativa"],
                "gabarito": r["gabarito"],
                "correta": r["correta"]
            })

        relatorio_alunos.append({
            "id": al["id"],
            "aruco_id": al["aruco_id"],
            "nome": al["nome"],
            "respondidas": len(resps_al),
            "acertos": acertos_al,
            "media_geral": pct_geral_al,
            "dif_turma": dif_turma,
            "tendencia": tendencia_al,
            "conjuntos_presentes": conjuntos_presentes,
            "total_conjuntos": len(conjuntos_relatorio),
            "evolucao": serie_individual,
            "historico": historico_itens
        })

    return jsonify({
        "turmas": turmas,
        "turma_atual_id": tid,
        "dias": dias,
        "resumo_turma": {
            "total_alunos": len(alunos),
            "conjuntos_aplicados": len(conjuntos_relatorio),
            "media_geral": media_geral_turma,
            "tendencia": tendencia_turma,
            "taxa_participacao": taxa_participacao,
            "total_respostas": total_resps_turma
        },
        "conjuntos": conjuntos_relatorio,
        "alunos": relatorio_alunos
    })


@app.route("/exportar_relatorio_individual/<int:aluno_id>")
def exportar_relatorio_individual(aluno_id):
    with db_lock:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("""
            SELECT a.aruco_id, a.nome AS aluno, t.nome AS turma
            FROM alunos a JOIN turmas t ON t.id = a.turma_id
            WHERE a.id = ?
        """, (aluno_id,))
        al = cur.fetchone()
        if not al:
            conn.close()
            return "Estudante não encontrado.", 404

        cur.execute("""
            SELECT r.atualizado_em, av.titulo, q.enunciado, r.alternativa, q.gabarito,
                   CASE WHEN r.correta = 1 THEN 'Acerto' ELSE 'Erro' END AS status
            FROM respostas r
            JOIN questoes q ON q.id = r.questao_id
            JOIN avaliacoes av ON av.id = q.avaliacao_id
            WHERE r.aluno_id = ?
            ORDER BY r.atualizado_em ASC
        """, (aluno_id,))
        rows = cur.fetchall()
        conn.close()

    output = io.StringIO()
    writer = csv.writer(output, delimiter=";")
    writer.writerow(["Estudante", al["aluno"], "Turma", al["turma"], "Cartão ArUco", f"{al['aruco_id']:02d}"])
    writer.writerow([])
    writer.writerow(["Data/Hora", "Conjunto de Avaliação", "Questão", "Resposta do Aluno", "Gabarito", "Resultado"])
    for r in rows:
        writer.writerow(list(r))

    nome_arq = f"relatorio_individual_{sanitizar_nome_arquivo(al['aluno'])}.csv"
    return Response(
        output.getvalue().encode("utf-8-sig"),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{nome_arq}"'}
    )


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=False)
