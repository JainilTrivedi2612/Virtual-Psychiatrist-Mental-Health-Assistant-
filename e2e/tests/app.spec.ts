import { expect, test, type Page } from "@playwright/test";

async function send(page: Page, text: string) {
  const before = await page.locator("main p.whitespace-pre-wrap").count();
  await page.getByRole("textbox", { name: "Your message" }).fill(text);
  await page.getByRole("textbox", { name: "Your message" }).press("Enter");
  // the user's message plus the counsellor's reply
  await expect(page.locator("main p.whitespace-pre-wrap")).toHaveCount(before + 2);
}

test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await page.evaluate(() => localStorage.clear());
  await page.reload();
});

test("health endpoint reports the active services", async ({ request }) => {
  const health = await (await request.get("/api/health")).json();
  expect(health).toMatchObject({ status: "ok", llm_mode: "demo", emotion_classifier: "retrieval", sessions_in_dataset: 500 });
  const counsellors = await (await request.get("/api/counsellors")).json();
  expect(counsellors.map((c: { id: string }) => c.id)).toEqual(["maya", "arjun", "elena", "sam"]);
});

test("student picks a counsellor and the conversation tracks emotion across turns", async ({ page }) => {
  await expect(page.getByRole("heading", { name: "Who would you like to talk to today?" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Talk to/ })).toHaveCount(4);

  await page.getByRole("button", { name: "Talk to Maya" }).click();
  await expect(page.getByText("Hello, I'm Dr. Maya").first()).toBeVisible();

  await send(page, "I feel so guilty, I keep procrastinating on my assignments");
  const stage = page.getByRole("complementary", { name: "Counsellor" });
  await expect(stage.getByText("Started with")).toBeVisible();
  await expect(stage.getByText("Message 1:")).toBeVisible();
  await expect(page.getByTitle("Emotion detected in this message")).toHaveCount(1);

  await send(page, "I also can't sleep and I'm exhausted all the time");
  await send(page, "Everyone expects me to top the class");
  await expect(stage.getByText("Message 3:")).toBeVisible();
  // turn 3 moves the conversation into the "Guide" stage
  await expect(stage.getByRole("listitem").filter({ hasText: "Guide" })).toHaveCSS("color", "rgb(255, 255, 255)");
  // Maya's CBT voice: asks to test the thought
  await expect(page.getByText(/evidence|all-or-nothing/).first()).toBeVisible();
});

test("each counsellor answers in their own style", async ({ page }) => {
  const replies: string[] = [];
  for (const name of ["Maya", "Arjun", "Elena", "Sam"]) {
    await page.getByRole("button", { name: "New conversation" }).first().click();
    await page.getByRole("button", { name: `Talk to ${name}` }).click();
    await send(page, "I have been really stressed about exams");
    replies.push((await page.locator("main p.whitespace-pre-wrap").last().textContent()) ?? "");
  }
  expect(new Set(replies).size).toBe(4);
});

test("multiple conversations are kept in the sidebar and survive a reload", async ({ page }) => {
  await page.getByRole("button", { name: "Talk to Arjun" }).click();
  await send(page, "Work is piling up and I feel burnt out");
  await page.getByRole("button", { name: "New conversation" }).first().click();
  await page.getByRole("button", { name: "Talk to Sam" }).click();
  await send(page, "I moved to a new city and feel lonely");

  const nav = page.getByRole("navigation", { name: "Conversations" });
  await expect(nav.getByText("Work is piling up and I feel burnt out")).toBeVisible();
  await expect(nav.getByText("I moved to a new city and feel lonely")).toBeVisible();

  await page.reload();
  await nav.getByText("Work is piling up and I feel burnt out").click();
  await expect(page.locator("main header").getByText("Arjun Mehta")).toBeVisible();
  await expect(page.locator("main").getByText("Work is piling up and I feel burnt out")).toBeVisible();

  await nav.getByRole("button", { name: /Delete conversation Work is piling up/ }).click({ force: true });
  await expect(nav.getByText("Work is piling up and I feel burnt out")).toHaveCount(0);
});

test("crisis language shows helplines instead of advice", async ({ page }) => {
  await page.getByRole("button", { name: "Talk to Elena" }).click();
  await send(page, "Honestly I don't want to live anymore");
  await expect(page.getByRole("alert")).toContainText("14416");
});

test("voice preview never breaks the page when TTS is unavailable", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.getByRole("button", { name: "Hear Maya's voice" }).click();
  await page.waitForTimeout(500);
  await page.getByRole("button", { name: "Talk to Maya" }).click();
  await page.getByRole("button", { name: /Hear Maya say this/ }).first().click();
  await page.waitForTimeout(500);
  expect(errors).toEqual([]);
});
