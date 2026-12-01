import { useEffect, useRef, useState, type SubmitEvent } from "react";
import { findTheses, type ApiClient } from "./api/client";
import { SearchResults, type SearchState } from "./SearchResults";
import { catalogs, defaultLanguage, otherLanguage, type Language } from "./texts";

export function App({ client }: { client: ApiClient }) {
  const [language, setLanguage] = useState<Language>(defaultLanguage);
  const [query, setQuery] = useState("");
  const [searchState, setSearchState] = useState<SearchState>(null);
  const searchesStarted = useRef(0);
  const texts = catalogs[language];
  const offeredLanguage = otherLanguage(language);

  // A screen reader picks its voice by the lang of the page, and the tab shows the title.
  useEffect(() => {
    document.documentElement.lang = language;
    document.title = texts.pageTitle;
  }, [language, texts]);

  function search(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    searchesStarted.current += 1;
    const thisSearch = searchesStarted.current;
    setSearchState({ kind: "searching" });
    void findTheses(client, query, language).then((found) => {
      // The answer to an older search can come after the answer to a newer one.
      if (thisSearch === searchesStarted.current) {
        setSearchState(found);
      }
    });
  }

  return (
    <main>
      <button
        type="button"
        lang={offeredLanguage}
        onClick={() => {
          setLanguage(offeredLanguage);
        }}
      >
        {texts.switchLanguage}
      </button>
      <h1>{texts.pageTitle}</h1>
      <form role="search" onSubmit={search}>
        <label>
          {texts.query}
          <input
            type="search"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
            }}
          />
        </label>
        <button type="submit">{texts.search}</button>
      </form>
      <SearchResults state={searchState} texts={texts} />
    </main>
  );
}
