/// <reference path="../rules.d.ts" />

function parsePythonVersion(version: string): { major: number; minor: number } | null {
  const match = version.trim().match(/^(\d+)\.(\d+)/);
  if (!match) return null;
  return { major: Number(match[1]), minor: Number(match[2]) };
}

function isAtLeastPython311(major: number, minor: number): boolean {
  return major > 3 || (major === 3 && minor >= 11);
}

function constraintRequiresPython311(constraint: string): boolean {
  const normalized = constraint.trim();

  // Accept explicit lower bounds: >=3.11, >=3.11.0
  const lowerBound = normalized.match(/^>=\s*(\d+)\.(\d+)/);
  if (lowerBound) {
    return isAtLeastPython311(Number(lowerBound[1]), Number(lowerBound[2]));
  }

  // Accept compatible release: ~=3.11, ~=3.11.0
  const compatible = normalized.match(/^~=\s*(\d+)\.(\d+)/);
  if (compatible) {
    return isAtLeastPython311(Number(compatible[1]), Number(compatible[2]));
  }

  // Accept exact or bare version: 3.11, 3.11.*, ==3.12
  const bare = parsePythonVersion(normalized.replace(/^==\s*/, ""));
  if (bare) {
    return isAtLeastPython311(bare.major, bare.minor);
  }

  return false;
}

export default {
  rules: {
    "dependency-manifest-exists": {
      description:
        "Project must declare dependencies in pyproject.toml or requirements.txt",
      async check(ctx) {
        const pyprojectFiles = await ctx.glob("pyproject.toml");
        const requirementsFiles = await ctx.glob("requirements*.txt");

        if (pyprojectFiles.length === 0 && requirementsFiles.length === 0) {
          ctx.report.violation({
            message:
              "No dependency manifest found. Create pyproject.toml (preferred) or requirements.txt per GEN-001.",
            fix: 'Run `uv init` or add pyproject.toml with [project] requires-python = ">=3.11".',
          });
        }
      },
    },
    "python-version-declared": {
      description:
        "Python version >= 3.11 must be declared in pyproject.toml or .python-version",
      async check(ctx) {
        const pyprojectFiles = await ctx.glob("pyproject.toml");
        const pythonVersionFiles = await ctx.glob(".python-version");

        if (pyprojectFiles.length > 0) {
          const file = pyprojectFiles[0];
          const content = await ctx.readFile(file);
          const match = content.match(/requires-python\s*=\s*["']([^"']+)["']/);

          if (!match) {
            ctx.report.violation({
              message:
                "pyproject.toml is missing [project] requires-python. GEN-001 requires Python 3.11+.",
              file,
              fix: 'Add requires-python = ">=3.11" under [project] in pyproject.toml.',
            });
            return;
          }

          if (!constraintRequiresPython311(match[1])) {
            ctx.report.violation({
              message: `requires-python "${match[1]}" does not mandate Python 3.11 or newer.`,
              file,
              fix: 'Set requires-python = ">=3.11" in pyproject.toml.',
            });
          }
          return;
        }

        if (pythonVersionFiles.length > 0) {
          const file = pythonVersionFiles[0];
          const version = await ctx.readFile(file);
          const parsed = parsePythonVersion(version);

          if (!parsed || !isAtLeastPython311(parsed.major, parsed.minor)) {
            ctx.report.violation({
              message:
                ".python-version must specify Python 3.11 or newer when pyproject.toml is absent.",
              file,
              fix: "Set .python-version to 3.11 or 3.12.",
            });
          }
          return;
        }

        const requirementsFiles = await ctx.glob("requirements*.txt");
        if (requirementsFiles.length > 0) {
          ctx.report.warning({
            message:
              "requirements.txt alone does not declare a Python version. Add pyproject.toml with requires-python or a .python-version file.",
            file: requirementsFiles[0],
            fix: 'Create pyproject.toml with requires-python = ">=3.11".',
          });
        }
      },
    },
  },
} satisfies RuleSet;
