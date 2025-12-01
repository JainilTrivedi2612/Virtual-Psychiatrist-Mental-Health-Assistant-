import { expect, test } from "@playwright/test";

test("works on a phone with the conversation drawer", async ({ page }) => {
  await page.goto("/");
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await page.getByRole("button", { name: "Talk to Sam" }).click();
  await page.getByRole("textbox", { name: "Your message" }).fill("I feel lonely at college");
  await page.getByRole("textbox", { name: "Your message" }).press("Enter");
  await expect(page.locator("main p.whitespace-pre-wrap")).toHaveCount(3);
  await page.getByRole("button", { name: "Open conversations" }).click();
  await expect(page.getByRole("navigation", { name: "Conversations" }).getByText("I feel lonely at college")).toBeVisible();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  expect(overflow).toBe(false);
});
