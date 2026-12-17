/*
 * Copyright (c) PyWhy contributors. All rights reserved.
 * Licensed under the MIT License.
 */

/*
 * Contract and rationale: doc/design/documentation-publishing.md (repository root).
 * docs_site.py injects a small HTML hook into each newly archived page. This
 * shared script reads the site-wide versions.json; archived HTML is not rebuilt
 * when versions change, so keep its hook IDs, elements and data-version compatible.
 * The RTD theme 2.x sidebar is enhanced when present; otherwise keep the inline
 * picker and static all-versions link. This is custom UI, not the RTD service widget.
 */
(() => {
    "use strict";
    const script = document.currentScript;
    const panel = document.getElementById("econml-docs-versions");
    // Locate the site from the shared asset, not the page's depth or hosting prefix.
    const base = new URL("../", script.src);
    const select = panel.querySelector("select");
    const go = document.createElement("button");
    go.type = "button";
    go.textContent = "Go";
    go.hidden = true;
    go.setAttribute("aria-label", "Go to selected documentation version");
    select.insertAdjacentElement("afterend", go);
    const status = panel.querySelector('[role="status"]');
    const currentLabel = panel.querySelector("strong");
    const sidebar = document.querySelector(".wy-nav-side");

    // Reuse RTD's styling hooks, but native details/summary owns open/close behavior.
    if (sidebar) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.className = "rst-current-version";
        summary.textContent = `Version: ${panel.dataset.version}`;
        const content = document.createElement("div");
        content.className = "rst-other-versions";
        content.append(currentLabel, panel.querySelector("a"), panel.querySelector("label"), select, go, status);
        details.append(summary, content);
        panel.replaceChildren(details);
        panel.classList.add("rst-versions");
        sidebar.classList.add("econml-has-versions");
        sidebar.append(panel);
    }

    const main = document.querySelector(".rst-content");
    if (panel.dataset.version === "prerelease") {
        showStableNotice(`${currentLabel.textContent}. `);
    }

    function versionPage(home) {
        const current = new URL(window.location.href);
        if (!current.pathname.startsWith(base.pathname)) {
            throw new Error("Current page is outside the documentation site");
        }
        let page = current.pathname.slice(base.pathname.length);
        // Named trees have a mount prefix; the stable copy at the site root does not.
        const prefix = `${panel.dataset.version}/`;
        if (page.startsWith(prefix)) {
            page = page.slice(prefix.length);
        }
        if (!page || page.endsWith("/")) {
            page += "index.html";
        }
        // "./" keeps a colon in a filename from being interpreted as a URL scheme.
        const target = new URL(`./${page}`, home);
        target.search = current.search;
        target.hash = current.hash;
        return target;
    }

    async function navigateToVersion(home) {
        const target = versionPage(home);
        const probe = new URL(target);
        probe.hash = "";
        const response = await fetch(probe, {method: "HEAD", cache: "no-cache"});
        // Missing pages are expected across releases; other failures must stay visible.
        if (response.status === 404) {
            window.location.assign(home);
        } else if (response.ok) {
            window.location.assign(target.href);
        } else {
            throw new Error(`HTTP ${response.status}`);
        }
    }

    function showStableNotice(message) {
        if (!main) {
            return;
        }
        const banner = document.createElement("div");
        banner.className = "econml-docs-notice";
        banner.setAttribute("role", "note");
        banner.textContent = message;
        const home = new URL("index.html", base).href;
        const stable = document.createElement("a");
        const updateStableLink = () => { stable.href = versionPage(home).href; };
        updateStableLink();
        window.addEventListener("hashchange", updateStableLink);
        window.addEventListener("popstate", updateStableLink);
        stable.textContent = "Read the stable documentation.";
        const noticeStatus = document.createElement("span");
        noticeStatus.setAttribute("role", "status");
        stable.addEventListener("click", async (event) => {
            // Leave new-tab/window gestures to the browser using the real page href.
            if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
                return;
            }
            event.preventDefault();
            noticeStatus.textContent = "Checking the stable documentation...";
            try {
                await navigateToVersion(home);
            } catch (error) {
                noticeStatus.textContent = "Could not check the stable documentation. Try again.";
                console.error("Could not open the stable documentation:", error);
            }
        });
        banner.append(stable, noticeStatus);
        main.prepend(banner);
    }

    async function switchVersion() {
        select.disabled = true;
        go.disabled = true;
        status.textContent = "Checking the selected version...";
        const currentOption = Array.from(select.options).find((option) => option.dataset.current === "true");
        try {
            await navigateToVersion(select.value);
            status.textContent = "";
        } catch (error) {
            status.textContent = "Could not check that version. Try again or use the all-versions link.";
            console.error("Could not switch documentation versions:", error);
        } finally {
            select.value = currentOption.value;
            select.disabled = false;
            go.disabled = false;
        }
    }

    async function loadVersions() {
        try {
            const response = await fetch(new URL("versions.json", base), {cache: "no-cache"});
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }
            const manifest = await response.json();
            if (manifest.schema !== 1 || !Array.isArray(manifest.versions) || !manifest.versions.length) {
                throw new Error("Invalid documentation manifest");
            }
            // Validate every entry before exposing controls; metadata is text, not markup.
            const seen = new Set();
            const options = manifest.versions.map((entry) => {
                if (!/^(prerelease|v\d+\.\d+\.\d+)$/.test(entry.id)
                    || entry.path !== `${entry.id}/` || typeof entry.label !== "string"
                    || seen.has(entry.id)) {
                    throw new Error("Invalid documentation version");
                }
                seen.add(entry.id);
                const option = document.createElement("option");
                option.textContent = entry.label + (entry.id === manifest.stable ? " (stable)" : "");
                option.value = new URL(`${entry.path}index.html`, base).href;
                option.selected = entry.id === panel.dataset.version;
                option.dataset.current = String(option.selected);
                return option;
            });
            if (!seen.has(panel.dataset.version) || !seen.has(manifest.stable) || manifest.stable === "prerelease") {
                throw new Error("Missing current or stable documentation");
            }
            if (panel.dataset.version !== "prerelease" && panel.dataset.version !== manifest.stable) {
                const current = manifest.versions.find((entry) => entry.id === panel.dataset.version);
                const stable = manifest.versions.find((entry) => entry.id === manifest.stable);
                showStableNotice(
                    `You are reading the ${current.label} documentation, not the current stable release (${stable.label}). `
                );
            }
            select.replaceChildren(...options);
            go.addEventListener("click", switchVersion);
            select.hidden = false;
            go.hidden = false;
        } catch (error) {
            status.textContent = "Version list unavailable. Use the all-versions link.";
            console.error("Could not load documentation versions:", error);
        }
    }

    loadVersions();
})();
