import type { SearchOutcome, ThesisHit } from "./api/client";
import type { Texts } from "./texts";

/** Catalog keys of the defence codes that DSpace writes. */
const defenceTexts: Readonly<Record<string, "defended" | "notDefended" | "recognized">> = {
  O: "defended",
  N: "notDefended",
  U: "recognized",
};

/** Where the search of the page is: null before the first one. */
export type SearchState = SearchOutcome | { kind: "searching" } | null;

export function SearchResults({ state, texts }: { state: SearchState; texts: Texts }) {
  return (
    <>
      {/* The region stays in the page, so a screen reader announces each new message. Every
          search says first that it runs, so a repeated message is announced again too. */}
      <p role="status">{describeState(state, texts)}</p>
      {state?.kind === "found" && state.theses.length > 0 && (
        <ol>
          {state.theses.map((thesis) => (
            <ThesisCard key={thesis.thesis_id} thesis={thesis} texts={texts} />
          ))}
        </ol>
      )}
    </>
  );
}

function ThesisCard({ thesis, texts }: { thesis: ThesisHit; texts: Texts }) {
  const kind = joinPresent(
    [thesis.thesis_type, describeDefence(thesis.defence_status, texts)],
    ", ",
  );
  const authors = thesis.authors.join(", ");
  const details = joinPresent([thesis.year?.toString(), thesis.faculty, kind], " · ");
  return (
    <li>
      <h2>
        {thesis.title === "" ? (
          <a href={thesis.dspace_url}>{texts.untitled}</a>
        ) : (
          <a href={thesis.dspace_url} lang={languageOfTitle(thesis)}>
            {thesis.title}
          </a>
        )}
      </h2>
      {authors !== "" && <p>{authors}</p>}
      {details !== "" && <p>{details}</p>}
    </li>
  );
}

function describeState(state: SearchState, texts: Texts): string {
  switch (state?.kind) {
    case undefined:
      return "";
    case "searching":
      return texts.searching;
    case "found":
      return state.theses.length === 0
        ? texts.noResults
        : `${texts.thesesFound} ${String(state.theses.length)}`;
    case "refused":
      return texts.refusedQuery;
    case "unavailable":
      return texts.unavailable;
  }
}

/** Return the text for a code of the defence, null for a missing or unknown code. */
function describeDefence(code: string | null, texts: Texts): string | null {
  const key = code === null ? undefined : defenceTexts[code];
  return key === undefined ? null : texts[key];
}

/**
 * Return the language of the title for the attribute lang, undefined when it is missing or
 * not two or three small letters.
 *
 * A screen reader reads the title in this language, and a value of another shape would make
 * the attribute invalid. The shape does not prove that the code exists.
 */
function languageOfTitle(thesis: ThesisHit): string | undefined {
  const code = thesis.title_language;
  return code !== null && /^[a-z]{2,3}$/.test(code) ? code : undefined;
}

function joinPresent(parts: (string | null | undefined)[], separator: string): string {
  return parts.filter((part) => part !== null && part !== undefined && part !== "").join(separator);
}
