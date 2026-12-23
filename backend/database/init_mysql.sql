-- TVG-Qwen3VL MySQL 8.0 Schema Initialization
-- Matches backend/database/models.py (SQLAlchemy 2.x)

CREATE DATABASE IF NOT EXISTS `tvg_qwen3vl`
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE `tvg_qwen3vl`;

CREATE TABLE IF NOT EXISTS `videos` (
  `id` VARCHAR(64) NOT NULL,
  `filename` VARCHAR(255) NOT NULL,
  `stored_path` VARCHAR(512) NOT NULL,
  `duration` FLOAT NOT NULL,
  `fps` FLOAT NOT NULL,
  `width` INT NOT NULL,
  `height` INT NOT NULL,
  `total_frames` INT NOT NULL,
  `file_size_bytes` INT NOT NULL DEFAULT 0,
  `codec` VARCHAR(64) NULL,
  `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `inference_tasks` (
  `id` VARCHAR(64) NOT NULL,
  `video_id` VARCHAR(64) NOT NULL,
  `query` TEXT NOT NULL,
  `model_key` VARCHAR(128) NOT NULL,
  `sampling_mode` VARCHAR(32) NOT NULL DEFAULT 'fixed',
  `fps` FLOAT NOT NULL DEFAULT 1.0,
  `status` VARCHAR(32) NOT NULL DEFAULT 'pending',
  `pred_start` FLOAT NULL,
  `pred_end` FLOAT NULL,
  `gt_start` FLOAT NULL,
  `gt_end` FLOAT NULL,
  `tiou` FLOAT NULL,
  `json_valid` TINYINT(1) NULL,
  `time_valid` TINYINT(1) NULL,
  `error_type` VARCHAR(64) NULL,
  `raw_output` TEXT NULL,
  `sampled_timestamps` JSON NULL,
  `coarse_proposal` JSON NULL,
  `num_frames` INT NULL,
  `latency_sec` FLOAT NULL,
  `peak_vram_mb` FLOAT NULL,
  `error_message` TEXT NULL,
  `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `finished_at` DATETIME(6) NULL,
  PRIMARY KEY (`id`),
  KEY `idx_tasks_video_id` (`video_id`),
  KEY `idx_tasks_status` (`status`),
  CONSTRAINT `fk_tasks_video` FOREIGN KEY (`video_id`) REFERENCES `videos` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
