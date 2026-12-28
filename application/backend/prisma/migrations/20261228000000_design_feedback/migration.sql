ALTER TABLE "designs"
  ADD COLUMN "rating" INTEGER,
  ADD COLUMN "feedbackComment" VARCHAR(500),
  ADD COLUMN "feedbackAt" TIMESTAMPTZ(3),
  ADD CONSTRAINT "design_feedback_valid" CHECK (
    ("rating" IS NULL AND "feedbackComment" IS NULL AND "feedbackAt" IS NULL)
    OR ("rating" IS NOT NULL AND "rating" BETWEEN 1 AND 5 AND "feedbackAt" IS NOT NULL)
  );
