ALTER TABLE tickets
  ADD COLUMN user_id VARCHAR(64) NULL,
  ADD COLUMN idempotency_key VARCHAR(64) NULL,
  ADD COLUMN action_digest VARCHAR(64) NULL,
  ADD UNIQUE KEY uq_tickets_idempotency_key (idempotency_key);
