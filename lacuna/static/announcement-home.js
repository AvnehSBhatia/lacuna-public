(() => {
  "use strict";
  const org = window.LACUNA_ORG, feed = document.querySelector("#feed"), status = document.querySelector("#status"), more = document.querySelector("#more");
  document.querySelector("#orgName").textContent = org.name;
  const search = document.querySelector("#research");
  search.href = `/${org.slug}/app`;
  search.addEventListener("click", () => { try { sessionStorage.setItem("lacuna-open-search", "1"); } catch {} });
  const dialog = document.querySelector("#announcementDialog"), dialogTitle = document.querySelector("#dialogTitle"), dialogMeta = document.querySelector("#dialogMeta"), dialogBody = document.querySelector("#dialogBody");
  document.querySelector("#dialogClose").addEventListener("click", () => dialog.close());
  let cursor = "", count = 0;
  async function load() {
    more.disabled = true; status.textContent = "Loading announcements…";
    try {
      const query = cursor ? `?cursor=${encodeURIComponent(cursor)}` : "";
      const response = await fetch(`/api/org/${org.slug}/announcements${query}`);
      if (!response.ok) throw new Error("Could not load announcements. Please try again.");
      const data = await response.json();
      for (const a of data.announcements) {
        const article = document.createElement("article"), trigger = document.createElement("button"), title = document.createElement("h2"), body = document.createElement("p"), meta = document.createElement("div");
        trigger.type = "button";
        title.textContent = a.title || "Announcement"; body.textContent = a.text;
        const date = new Date(a.at); const when = Number.isNaN(date.valueOf()) ? a.at : date.toLocaleString();
        const details = [a.name, when, a.updated_at ? "Edited" : ""].filter(Boolean).join(" \u00b7 ");
        meta.className = "meta"; meta.textContent = details;
        trigger.append(title, body, meta); article.append(trigger); feed.append(article); count++;
        trigger.addEventListener("click", () => {
          dialogTitle.textContent = a.title || "Announcement";
          dialogBody.textContent = a.text;
          dialogMeta.textContent = details;
          dialog.showModal();
        });
      }
      cursor = data.next_cursor || ""; more.hidden = !cursor; more.textContent = "Load more";
      status.textContent = count ? "" : "No announcements yet.";
    } catch (error) { status.textContent = error.message; more.hidden = false; more.textContent = "Try again"; }
    finally { more.disabled = false; }
  }
  more.addEventListener("click", load); load();
})();
