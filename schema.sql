PRAGMA foreign_keys = ON;

-- 1. Turmas (permite reutilizar os mesmos cartões ArUco 0..49 em salas diferentes)
CREATE TABLE IF NOT EXISTS turmas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nome TEXT NOT NULL UNIQUE,
    cor TEXT NOT NULL DEFAULT '#2563eb'
);

-- 2. Alunos vinculados à turma e ao identificador numérico do cartão ArUco
CREATE TABLE IF NOT EXISTS alunos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    turma_id INTEGER NOT NULL,
    aruco_id INTEGER NOT NULL CHECK (aruco_id BETWEEN 0 AND 49),
    nome TEXT NOT NULL,
    ativo INTEGER NOT NULL DEFAULT 1 CHECK (ativo IN (0, 1)),
    UNIQUE (turma_id, aruco_id),
    FOREIGN KEY (turma_id) REFERENCES turmas(id) ON DELETE CASCADE
);

-- 3. Pacotes / Pastas temáticas com metadados pedagógicos
CREATE TABLE IF NOT EXISTS pacotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nome TEXT NOT NULL UNIQUE,
    disciplina TEXT DEFAULT 'Matemática',
    nivel TEXT DEFAULT 'Ensino Fundamental'
);

-- 4. Tabela associativa (N:N) para atribuir pacotes a múltiplas turmas
CREATE TABLE IF NOT EXISTS pacote_turmas (
    pacote_id INTEGER NOT NULL,
    turma_id INTEGER NOT NULL,
    PRIMARY KEY (pacote_id, turma_id),
    FOREIGN KEY (pacote_id) REFERENCES pacotes(id) ON DELETE CASCADE,
    FOREIGN KEY (turma_id) REFERENCES turmas(id) ON DELETE CASCADE
);

-- 5. Conjuntos de Avaliação (com vínculo opcional a pacote e exclusão lógica na lixeira)
CREATE TABLE IF NOT EXISTS avaliacoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pacote_id INTEGER NULL,
    titulo TEXT NOT NULL,
    modificado_em TEXT NOT NULL,
    na_lixeira INTEGER NOT NULL DEFAULT 0 CHECK (na_lixeira IN (0, 1)),
    FOREIGN KEY (pacote_id) REFERENCES pacotes(id) ON DELETE SET NULL
);

-- 6. Questões Objetivas com alternativas para projeção e gabarito
CREATE TABLE IF NOT EXISTS questoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    avaliacao_id INTEGER NOT NULL,
    enunciado TEXT NOT NULL,
    alt_a TEXT DEFAULT '',
    alt_b TEXT DEFAULT '',
    alt_c TEXT DEFAULT '',
    alt_d TEXT DEFAULT '',
    gabarito TEXT NOT NULL CHECK (gabarito IN ('A', 'B', 'C', 'D')),
    FOREIGN KEY (avaliacao_id) REFERENCES avaliacoes(id) ON DELETE CASCADE
);

-- 7. Coleta de Respostas em Tempo Real (com upsert por aluno e questão)
CREATE TABLE IF NOT EXISTS respostas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    questao_id INTEGER NOT NULL,
    aluno_id INTEGER NOT NULL,
    alternativa TEXT NOT NULL CHECK (alternativa IN ('A', 'B', 'C', 'D')),
    correta INTEGER NOT NULL CHECK (correta IN (0, 1)),
    atualizado_em TEXT NOT NULL,
    UNIQUE (questao_id, aluno_id),
    FOREIGN KEY (questao_id) REFERENCES questoes(id) ON DELETE CASCADE,
    FOREIGN KEY (aluno_id) REFERENCES alunos(id) ON DELETE CASCADE
);