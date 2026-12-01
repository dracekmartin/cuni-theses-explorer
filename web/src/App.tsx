import { useState, type SubmitEvent } from "react";
import { findTheses, type ApiClient, type ThesisHit } from "./api/client";
import { texts } from "./texts";

export function App({ client }: { client: ApiClient }) {
  const [query, setQuery] = useState("");
  const [theses, setTheses] = useState<ThesisHit[]>([]);

  function search(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    void findTheses(client, query).then(setTheses);
  }

  return (
    <main>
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
