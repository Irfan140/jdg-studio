CREATE TYPE "Role" AS ENUM ('USER', 'ADMIN');
ALTER TABLE "users" ADD COLUMN "role" "Role" NOT NULL DEFAULT 'USER';
CREATE INDEX "designs_mode_feedbackAt_idx" ON "designs" ("mode", "feedbackAt");
