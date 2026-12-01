import { useEffect, useState, type SubmitEvent } from "react";
import { findTheses, type ApiClient, type ThesisHit } from "./api/client";
import { catalogs, defaultLanguage, otherLanguage, type Language } from "./texts";

export function App({ client }: { client: ApiClient }) {
  const [language, setLanguage] = useState<Language>(defaultLanguage);
  const [query, setQuery] = useState("");
  const [theses, setTheses] = useState<ThesisHit[]>([]);
  const texts = catalogs[language];
  const offeredLanguage = otherLanguage(language);

  // A screen reader picks its voice by the lang of the page, and the tab shows the title.
  useEffect(() => {
    document.documentElement.lang = language;
    document.title = texts.pageTitle;
  }, [language, texts]);

  function search(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    void findTheses(client, query, language).then(setTheses);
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
      <ul>
        {theses.map((thesis) => (
          <li key={thesis.thesis_id}>{thesis.thesis_id}</li>
        ))}
      </ul>
    </main>
  );
}
