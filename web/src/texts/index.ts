import { cs } from "./cs";
import { en } from "./en";

/** A language of the UI. The API takes it as `lang`. */
export type Language = "cs" | "en";

/** The language of a new page, which index.html also names before the script runs. */
export const defaultLanguage: Language = "cs";

/** The keys come from the Czech catalog, and every other catalog has the same ones. */
export type Texts = Readonly<Record<keyof typeof cs, string>>;

export const catalogs: Readonly<Record<Language, Texts>> = { cs, en };

/** Return the language that the switch offers, the other one of the two. */
export function otherLanguage(language: Language): Language {
  return language === "cs" ? "en" : "cs";
}
