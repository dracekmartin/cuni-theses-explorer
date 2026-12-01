import { expect, test } from "vitest";
import indexHtml from "../../index.html?raw";
import { catalogs, defaultLanguage } from ".";

test("index.html names the language and the title of the default catalog", () => {
  expect(indexHtml).toContain(`<html lang="${defaultLanguage}">`);
  expect(indexHtml).toContain(`<title>${catalogs[defaultLanguage].pageTitle}</title>`);
});

test("every catalog has the keys of the Czech one", () => {
  const czechKeys = Object.keys(catalogs.cs).sort();

  for (const catalog of Object.values(catalogs)) {
    expect(Object.keys(catalog).sort()).toEqual(czechKeys);
  }
});

test("no catalog has an empty text", () => {
  for (const catalog of Object.values(catalogs)) {
    expect(Object.values(catalog).filter((text) => text.trim() === "")).toEqual([]);
  }
});
