// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test } from "vitest";
import { SearchResults, type SearchState } from "./SearchResults";
import { buildThesisHit } from "./testing/theses";
import { catalogs } from "./texts";

afterEach(cleanup);

const texts = catalogs.cs;

test("a thesis shows its title as a link to DSpace, its authors and its details", () => {
  const thesis = buildThesisHit("fake-thesis-1", {
    title: "Made-up title",
    title_language: "en",
    authors: ["Jana Smyšlená", "Petr Vymyšlený"],
    year: 2024,
    faculty: "Made-up faculty",
    thesis_type: "diplomová práce",
    defence_status: "O",
  });
  render(<SearchResults state={{ kind: "found", theses: [thesis] }} texts={texts} />);

  const link = screen.getByRole("link", { name: "Made-up title" });
  expect(link.getAttribute("href")).toBe(thesis.dspace_url);
  expect(link.getAttribute("lang")).toBe("en");
  expect(screen.getByText("Jana Smyšlená, Petr Vymyšlený")).toBeDefined();
  expect(screen.getByText("2024 · Made-up faculty · diplomová práce, obhájeno")).toBeDefined();
});

test("a thesis without its fields shows no gaps and no invalid language", () => {
  const thesis = buildThesisHit("fake-thesis-1", {
    title: "",
    title_language: "made-up",
    authors: [],
    year: null,
    faculty: null,
    thesis_type: null,
    defence_status: "X",
  });
  render(<SearchResults state={{ kind: "found", theses: [thesis] }} texts={texts} />);

  const link = screen.getByRole("link", { name: texts.untitled });
  expect(link.hasAttribute("lang")).toBe(false);
  expect(screen.getByRole("listitem").querySelectorAll("p")).toHaveLength(0);
});

test("the theses keep the order of the API", () => {
  const theses = [buildThesisHit("fake-thesis-2"), buildThesisHit("fake-thesis-1")];
  render(<SearchResults state={{ kind: "found", theses }} texts={texts} />);

  expect(screen.getAllByRole("link").map((link) => link.textContent)).toEqual(
    theses.map((thesis) => thesis.title),
  );
});

test.each<[SearchState, string]>([
  [null, ""],
  [{ kind: "searching" }, texts.searching],
  [
    { kind: "found", theses: [buildThesisHit("fake-thesis-1"), buildThesisHit("fake-thesis-2")] },
    `${texts.thesesFound} 2`,
  ],
  [{ kind: "found", theses: [] }, texts.noResults],
  [{ kind: "refused" }, texts.refusedQuery],
  [{ kind: "unavailable" }, texts.unavailable],
])("the status for %j says %j", (state, message) => {
  render(<SearchResults state={state} texts={texts} />);

  expect(screen.getByRole("status").textContent).toBe(message);
});

test("no list of theses shows while a search runs", () => {
  render(<SearchResults state={{ kind: "searching" }} texts={texts} />);

  expect(screen.queryByRole("list")).toBeNull();
});
