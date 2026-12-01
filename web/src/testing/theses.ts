import type { components } from "../api/schema";

type ThesisHit = components["schemas"]["ThesisHit"];
type SearchResponse = components["schemas"]["SearchResponse"];

/** Return a made-up thesis of a result, where `fields` replace the made-up values. */
export function buildThesisHit(id: string, fields: Partial<ThesisHit> = {}): ThesisHit {
  return {
    thesis_id: id,
    version: 1,
    score: 0.5,
    title: `Made-up title of ${id}`,
    title_language: "en",
    authors: ["Jana Smyšlená"],
    year: 2024,
    faculty: "Matematicko-fyzikální fakulta",
    thesis_type: "diplomová práce",
    defence_status: "O",
    dspace_url: `https://dspace.example/${id}`,
    ...fields,
  };
}

export function buildSearchResponse(theses: ThesisHit[]): SearchResponse {
  return { fingerprint: "fake-fingerprint", theses };
}
