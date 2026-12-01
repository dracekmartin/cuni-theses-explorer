import js from "@eslint/js";
import prettier from "eslint-config-prettier/flat";
import react from "eslint-plugin-react";
import reactHooks from "eslint-plugin-react-hooks";
import { defineConfig, globalIgnores } from "eslint/config";
import tseslint from "typescript-eslint";

// Texts that a user reads or hears stay out of JSX, so that the UI can change its language.
// react/jsx-no-literals in eslint-plugin-react 7.37.5 cannot pick single attributes: it
// checks every attribute value, type="search" included, or none with ignoreProps. It
// therefore checks the text between tags, and these selectors the attributes that a user
// reads or hears. They find a string written as the value, or as a direct operand of an
// operator such as +, ?:, && or ||. Between tags, jsx-no-literals misses such an operand
// of ?:, && and ||, so a selector finds it there too.
const spokenAttribute =
  "JSXAttribute[name.name=/^(alt|title|placeholder|label|aria-label|aria-description|aria-roledescription|aria-valuetext)$/]";
// A string with no visible character stays allowed: alt="" marks a decorative image.
const writtenText = `:matches(Literal[raw=/^["']\\s*[^\\s"']/], TemplateLiteral)`;
const operator = ":matches(BinaryExpression, ConditionalExpression, LogicalExpression)";
const condition = ":matches(ConditionalExpression, LogicalExpression)";

export default defineConfig([
  globalIgnores(["dist/", "playwright-report/", "test-results/", "src/api/schema.d.ts"]),
  js.configs.recommended,
  tseslint.configs.strictTypeChecked,
  tseslint.configs.stylisticTypeChecked,
  {
    languageOptions: {
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
  },
  {
    files: ["src/**/*.{ts,tsx}"],
    extends: [
      react.configs.flat.recommended,
      react.configs.flat["jsx-runtime"],
      reactHooks.configs.flat.recommended,
    ],
    settings: { react: { version: "detect" } },
    rules: {
      "react/jsx-no-literals": ["error", { noStrings: true, ignoreProps: true }],
      "no-restricted-syntax": [
        "error",
        {
          selector: [
            `${spokenAttribute} > ${writtenText}`,
            `${spokenAttribute} > JSXExpressionContainer > ${writtenText}`,
            `${spokenAttribute} > JSXExpressionContainer > ${operator} > ${writtenText}`,
          ].join(", "),
          message: "A user reads or hears this attribute, so its text does not belong in JSX.",
        },
        {
          selector: `:matches(JSXElement, JSXFragment) > JSXExpressionContainer > ${condition} > ${writtenText}`,
          message: "A user reads this text, so it does not belong in JSX.",
        },
      ],
    },
  },
  // No tsconfig includes the JavaScript files, so the rules that need types cannot run on them.
  { files: ["**/*.js"], extends: [tseslint.configs.disableTypeChecked] },
  prettier,
]);
