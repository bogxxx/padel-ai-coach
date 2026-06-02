/// <reference path="../rules.d.ts" />

const COACHING_REPORT_SCHEMA_PATH =
  "src/padel_ai_coach/report/schema/coaching_report.schema.json";

export default {
  rules: {
    "coaching-report-schema-exists": {
      description:
        "Coaching report JSON Schema must exist at the path mandated by ARCH-004",
      async check(ctx) {
        const schemaFiles = await ctx.glob(COACHING_REPORT_SCHEMA_PATH);

        if (schemaFiles.length === 0) {
          ctx.report.violation({
            message: `Missing coaching report schema. Create ${COACHING_REPORT_SCHEMA_PATH} per ARCH-004.`,
            fix: `Add ${COACHING_REPORT_SCHEMA_PATH} with JSON Schema draft 2020-12 defining metadata, diagnosis, key_errors, monthly_plan, training_recommendations, and analysis_blocks.`,
          });
          return;
        }

        const file = schemaFiles[0];
        let schema: unknown;

        try {
          schema = await ctx.readJSON(file);
        } catch {
          ctx.report.violation({
            message: `Coaching report schema at ${file} is not valid JSON.`,
            file,
            fix: "Fix JSON syntax in coaching_report.schema.json.",
          });
          return;
        }

        if (typeof schema !== "object" || schema === null) {
          ctx.report.violation({
            message: "Coaching report schema root must be a JSON object.",
            file,
          });
          return;
        }

        const root = schema as Record<string, unknown>;

        if (root.title !== "CoachingReport") {
          ctx.report.warning({
            message:
              'Coaching report schema should set "title": "CoachingReport" for tooling consistency.',
            file,
          });
        }

        const requiredTopLevel = [
          "metadata",
          "diagnosis",
          "key_errors",
          "monthly_plan",
          "training_recommendations",
          "analysis_blocks",
        ];

        const required = root.required;
        if (!Array.isArray(required)) {
          ctx.report.violation({
            message:
              "Coaching report schema must declare a top-level required array.",
            file,
            fix: `Add "required": ${JSON.stringify(requiredTopLevel)} to the schema root.`,
          });
          return;
        }

        for (const field of requiredTopLevel) {
          if (!required.includes(field)) {
            ctx.report.violation({
              message: `Coaching report schema root.required must include "${field}".`,
              file,
              fix: `Add "${field}" to the root required array in coaching_report.schema.json.`,
            });
          }
        }
      },
    },
  },
} satisfies RuleSet;
