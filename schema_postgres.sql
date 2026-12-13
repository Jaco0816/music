-- ============================================================================
-- music_db (PostgreSQL 版)  由 schema_mysql.sql 遷移而來
--
-- 與 MySQL 版的差異:
--   * 不含 DROP/CREATE DATABASE (Render 已替你建好資料庫);全部使用 IF NOT EXISTS,可重複執行
--   * TINYINT -> SMALLINT;DATETIME -> TIMESTAMPTZ (一律以 UTC 儲存)
--   * AUTO_INCREMENT -> GENERATED ALWAYS AS IDENTITY
--   * ENUM -> TEXT + CHECK
--   * GROUP_CONCAT -> string_agg
--   * songs 新增 valence / acousticness / instrumentalness / liveness /
--     speechiness / popularity / explicit,供推薦引擎、Qdrant 向量與第 8 章分類模型使用
-- ============================================================================

CREATE TABLE IF NOT EXISTS artists (
    artist_id    CHAR(18)     PRIMARY KEY,
    artist_name  VARCHAR(255) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS songs (
    song_id           CHAR(18)     PRIMARY KEY,
    track_id          CHAR(18)     NOT NULL UNIQUE,
    title             VARCHAR(255) NOT NULL,
    release_title     VARCHAR(255),
    artist_id         CHAR(18)     NOT NULL REFERENCES artists(artist_id),
    year              SMALLINT,
    release_date      DATE,
    duration          NUMERIC(9,3),
    tempo             NUMERIC(7,3),
    loudness          NUMERIC(6,3),
    song_key          SMALLINT CHECK (song_key IS NULL OR song_key BETWEEN 0 AND 11),
    song_mode         SMALLINT CHECK (song_mode IS NULL OR song_mode IN (0, 1)),
    time_signature    SMALLINT,
    danceability      NUMERIC(6,4),
    energy            NUMERIC(6,4),
    valence           NUMERIC(6,4),
    acousticness      NUMERIC(6,4),
    instrumentalness  NUMERIC(6,4),
    liveness          NUMERIC(6,4),
    speechiness       NUMERIC(6,4),
    popularity        SMALLINT CHECK (popularity IS NULL OR popularity BETWEEN 0 AND 100),
    explicit          BOOLEAN,
    id_source         VARCHAR(16)  NOT NULL DEFAULT 'synthetic'
);
CREATE INDEX IF NOT EXISTS idx_songs_artist ON songs (artist_id);
CREATE INDEX IF NOT EXISTS idx_songs_year   ON songs (year);

CREATE TABLE IF NOT EXISTS song_artists (
    song_id    CHAR(18) NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    artist_id  CHAR(18) NOT NULL REFERENCES artists(artist_id),
    position   SMALLINT NOT NULL,
    PRIMARY KEY (song_id, artist_id)
);
CREATE INDEX IF NOT EXISTS idx_sa_artist ON song_artists (artist_id);

CREATE TABLE IF NOT EXISTS genres (
    genre_id  INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    genre     VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS song_genres (
    song_id   CHAR(18) NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    genre_id  INTEGER  NOT NULL REFERENCES genres(genre_id),
    PRIMARY KEY (song_id, genre_id)
);
CREATE INDEX IF NOT EXISTS idx_sg_genre ON song_genres (genre_id);

CREATE TABLE IF NOT EXISTS song_id_map (
    spotify_id   VARCHAR(22) PRIMARY KEY,
    song_id      CHAR(18)    NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    msd_song_id  CHAR(18)
);
CREATE INDEX IF NOT EXISTS idx_map_msd ON song_id_map (msd_song_id);

CREATE TABLE IF NOT EXISTS users (
    user_id          CHAR(40)    PRIMARY KEY,
    spotify_user_id  VARCHAR(64) UNIQUE
);

CREATE TABLE IF NOT EXISTS playlist_events (
    user_id   CHAR(40)    NOT NULL REFERENCES users(user_id),
    song_id   CHAR(18)    NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    added_at  TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (user_id, song_id)
);
CREATE INDEX IF NOT EXISTS idx_pe_added ON playlist_events (added_at);

CREATE TABLE IF NOT EXISTS listening_history (
    user_id     CHAR(40)    NOT NULL REFERENCES users(user_id),
    song_id     CHAR(18)    NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    source      VARCHAR(20) NOT NULL,
    play_count  INTEGER     NOT NULL CHECK (play_count > 0),
    PRIMARY KEY (user_id, song_id, source)
);
CREATE INDEX IF NOT EXISTS idx_lh_song ON listening_history (song_id);

-- 網頁上的行為紀錄 (喜歡 / 不喜歡 / 跳過 / 播放)
CREATE TABLE IF NOT EXISTS user_events (
    event_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id     VARCHAR(64) NOT NULL,
    song_id     CHAR(18)    NOT NULL,
    event_type  TEXT        NOT NULL CHECK (event_type IN ('play','complete','like','skip','dislike')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_ue_user ON user_events (user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_ue_song ON user_events (song_id);

CREATE OR REPLACE VIEW v_songs AS
SELECT s.song_id, s.title, a.artist_name AS main_artist,
       (SELECT string_agg(x.artist_name, ' / ' ORDER BY sa.position)
          FROM song_artists sa JOIN artists x ON x.artist_id = sa.artist_id
         WHERE sa.song_id = s.song_id) AS all_artists,
       s.release_title, s.year, s.duration,
       s.energy, s.danceability, s.valence, s.acousticness, s.tempo, s.popularity,
       (SELECT string_agg(g.genre, ',' ORDER BY g.genre_id)
          FROM song_genres sg JOIN genres g ON g.genre_id = sg.genre_id
         WHERE sg.song_id = s.song_id) AS genres
FROM songs s
JOIN artists a ON a.artist_id = s.artist_id;
