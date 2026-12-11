/*
  Builds the pages from the files in /content.
  You should not need to edit this file to add or remove projects, papers or jobs.
*/
(function () {
  "use strict";

  var C = window.CONTENT || {};
  var site = C.site || {};
  var page = document.body.getAttribute("data-page");
  document.documentElement.classList.add("js");

  /* ---------- helpers ---------- */
  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
  function $(sel) { return document.querySelector(sel); }
  function fill(sel, html) { var n = $(sel); if (n) n.innerHTML = html; return n; }
  function list(arr) { return Array.isArray(arr) ? arr.filter(Boolean) : []; }
  function ext(url) { return /^https?:/i.test(url) ? ' target="_blank" rel="noopener"' : ""; }
  function doiUrl(doi) { return "https://doi.org/" + doi; }
  // Content files use paths like "assets/img/x.webp"; pages live in folders, so resolve them from the site root.
  function path(p) { return /^([a-z]+:|\/|#)/i.test(p) ? p : "/" + p; }

  var ICON = {
    chevron: '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M7 4l5 5-5 5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    arrow: '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M4 10L10 4M5 4h5v5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    menu: '<svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true"><path d="M3 6h14M3 14h14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
    mail: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6.5h18v11H3z M3 7l9 6.5L21 7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>',
    linkedin: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M4.98 3.5a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5zM3 9.5h4V21H3zM9.5 9.5h3.8v1.6h.06c.53-1 1.83-2.06 3.77-2.06 4.03 0 4.77 2.65 4.77 6.1V21h-4v-5.1c0-1.22-.02-2.78-1.7-2.78-1.7 0-1.96 1.33-1.96 2.7V21h-4z"/></svg>',
    github: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.7c-2.78.6-3.37-1.34-3.37-1.34-.45-1.16-1.11-1.47-1.11-1.47-.9-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.89 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.56-1.11-4.56-4.95 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.65 0 0 .84-.27 2.75 1.02a9.5 9.5 0 0 1 5 0c1.91-1.29 2.75-1.02 2.75-1.02.55 1.38.2 2.4.1 2.65.64.7 1.03 1.59 1.03 2.68 0 3.85-2.34 4.7-4.57 4.94.36.31.68.92.68 1.86v2.76c0 .27.18.58.69.48A10 10 0 0 0 12 2z"/></svg>',
    scholar: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 3 1.5 10.2l3.6 2.4A7 7 0 0 1 12 9a7 7 0 0 1 6.9 3.6l3.6-2.4zM12 11a5 5 0 1 0 0 10 5 5 0 0 0 0-10z"/></svg>',
  };

  function media(image, alt, extraClass) {
    if (!image) return "";
    if (image.indexOf("drawing:") === 0) {
      var svg = (window.DRAWINGS || {})[image.slice(8)] || "";
      return '<div class="card-media is-drawing ' + (extraClass || "") + '">' + svg + "</div>";
    }
    return '<div class="card-media ' + (extraClass || "") + '"><img src="' + esc(path(image)) + '" alt="' + esc(alt) + '" loading="lazy" decoding="async"></div>';
  }

  function authorsHtml(authors) {
    return list(authors)
      .map(function (a) { return /christakakis/i.test(a) ? "<b>" + esc(a) + "</b>" : esc(a); })
      .join(", ");
  }

  function sortedPubs() {
    return list(C.publications).slice().sort(function (a, b) { return (b.year || 0) - (a.year || 0); });
  }

  /* ---------- header and footer (shared by every page) ---------- */
  var NAV = [
    { href: "/", label: "Home", id: "home" },
    { href: "/experience/", label: "Experience", id: "experience" },
    { href: "/projects/", label: "Projects", id: "projects" },
    { href: "/publications/", label: "Publications", id: "publications" },
  ];

  function renderHeader() {
    var names = String(site.name || "").split(" ");
    var links = NAV.map(function (n) {
      return '<li><a href="' + n.href + '"' + (n.id === page ? ' aria-current="page"' : "") + ">" + n.label + "</a></li>";
    }).join("");
    fill("#site-header",
      '<nav class="nav-pill" aria-label="Main">' +
        '<a class="brand" href="/"><span>' + esc(names[0]) + "</span><span>" + esc(names.slice(1).join(" ")) + "</span></a>" +
        '<ul class="nav-links" id="nav-links">' + links +
          '<li class="nav-links-cta"><a href="#contact">Get in touch</a></li>' +
        "</ul>" +
        '<a class="btn btn-primary btn-small nav-cta" href="#contact">Get in touch</a>' +
        '<button class="nav-toggle" type="button" aria-expanded="false" aria-controls="nav-links">' + ICON.menu + '<span class="visually-hidden">Menu</span></button>' +
      "</nav>");

    var toggle = $(".nav-toggle"), menu = $("#nav-links");
    if (toggle && menu) {
      toggle.addEventListener("click", function () {
        var open = toggle.getAttribute("aria-expanded") === "true";
        toggle.setAttribute("aria-expanded", String(!open));
        menu.classList.toggle("is-open", !open);
      });
      menu.addEventListener("click", function (e) {
        if (e.target.closest("a")) { toggle.setAttribute("aria-expanded", "false"); menu.classList.remove("is-open"); }
      });
      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape" && menu.classList.contains("is-open")) {
          toggle.setAttribute("aria-expanded", "false"); menu.classList.remove("is-open"); toggle.focus();
        }
      });
    }
  }

  // Profile links from content/site.js, shown in the hero and the contact section.
  function socialLinks() {
    var l = site.links || {};
    return [
      l.linkedin && { url: l.linkedin, label: "LinkedIn", icon: ICON.linkedin },
      l.github && { url: l.github, label: "GitHub", icon: ICON.github },
      l.scholar && { url: l.scholar, label: "Google Scholar", icon: ICON.scholar },
    ].filter(Boolean);
  }

  function renderContact() {
    var socials = socialLinks();
    var c = site.contact || {};
    var email = [].concat(site.email || []).join("@");  // joined here so the full address is never in a file
    fill("#contact",
      '<div class="wrap contact-inner">' +
        "<div>" +
          '<h2 id="contact-title">' + esc(c.heading || "Get in touch") + "</h2>" +
          '<p class="contact-text">' + esc(c.text) + "</p>" +
          '<div class="contact-actions">' +
            '<a class="btn btn-primary" href="mailto:' + esc(email) + '">' + esc(email) + '<span class="btn-icon">' + ICON.arrow + "</span></a>" +
            '<button class="btn btn-plain" type="button" data-copy="' + esc(email) + '">Copy email</button>' +
            '<span class="copy-status" role="status" aria-live="polite"></span>' +
          "</div>" +
        "</div>" +
        '<ul class="social">' + socials.map(function (s) {
          return '<li><a href="' + esc(s.url) + '" target="_blank" rel="noopener"><span class="label">' + s.icon + esc(s.label) + "</span>" + ICON.arrow + "</a></li>";
        }).join("") + "</ul>" +
      "</div>");

    var btn = $("[data-copy]"), status = $(".copy-status");
    if (btn && navigator.clipboard) {
      btn.addEventListener("click", function () {
        navigator.clipboard.writeText(btn.getAttribute("data-copy")).then(function () {
          status.textContent = "Copied";
          setTimeout(function () { status.textContent = ""; }, 2500);
        });
      });
    } else if (btn) { btn.hidden = true; }

    fill("#site-footer", '<div class="wrap"><span>© ' + new Date().getFullYear() + " " + esc(site.name) + "</span></div>");
  }

  /* ---------- Home ---------- */
  function renderHome() {
    var h = site.hero || {};
    fill("#hero-text",
      (site.availability && site.availability.show ? '<p class="hero-availability">' + esc(site.availability.text) + "</p>" : "") +
      '<p class="hero-greeting">' + esc(h.greeting) + "</p>" +
      "<h1>" + esc(h.headline) + "</h1>" +
      '<p class="hero-intro">' + esc(h.intro) + "</p>" +
      '<div class="hero-actions">' +
        '<a class="btn btn-primary" href="/projects/">See my projects<span class="btn-icon">' + ICON.arrow + "</span></a>" +
        '<a class="btn btn-plain" href="/experience/">Experience and CV</a>' +
      "</div>" +
      '<ul class="hero-social" aria-label="Profiles">' + socialLinks().map(function (s) {
        return '<li><a href="' + esc(s.url) + '" target="_blank" rel="noopener">' + s.icon + esc(s.label) + "</a></li>";
      }).join("") + "</ul>");
    var img = $("#hero-photo");
    if (img && h.photo) { img.src = path(h.photo); img.alt = h.photoAlt || ""; }

    fill("#orgs-list", list(site.organisations).map(function (o) {
      var inner = '<span class="orgs-name">' + esc(o.name) + '</span>' + [].concat(o.detail || []).map(function (d) { return '<span class="orgs-detail">' + esc(d) + "</span>"; }).join("");
      return "<li>" + (o.url ? '<a href="' + esc(o.url) + '" target="_blank" rel="noopener">' + inner + "</a>" : inner) + "</li>";
    }).join(""));

    fill("#about-body",
      list(site.about).map(function (p) { return "<p>" + esc(p) + "</p>"; }).join("") +
      '<ul class="facts">' + list(site.facts).map(function (f) {
        return "<li><strong>" + esc(f.value) + "</strong><span>" + esc(f.label) + "</span></li>";
      }).join("") + "</ul>");

    fill("#expertise", list(site.expertise).map(function (e) {
      return "<li><h3>" + esc(e.title) + "</h3><p>" + esc(e.text) + "</p>" +
        (e.tags && e.tags.length ? '<p class="tools">' + list(e.tags).map(esc).join(", ") + "</p>" : "") + "</li>";
    }).join(""));

    fill("#featured-projects", list(C.projects).filter(function (p) { return p.featured; }).map(function (p) {
      return '<li><article class="card">' + media(p.image, p.imageAlt) +
        '<div class="card-body"><p class="card-meta">' + esc(p.type) + "</p>" +
        '<h3><a href="/projects/#' + esc(p.slug) + '">' + esc(p.title) + "</a></h3>" +
        "<p>" + esc(p.summary) + "</p></div></article></li>";
    }).join(""));

    fill("#recent-pubs", sortedPubs().slice(0, 4).map(pubRow).join(""));
    renderPhotos();
  }

  /* Photo slider: every slide sits in the same fixed-size frame, so changing photo never moves the page. */
  function renderPhotos() {
    var photos = list(site.photos), root = $("#photos");
    if (!root) return;
    if (!photos.length) { root.closest("section").hidden = true; return; }
    var n = photos.length, current = 0;
    root.innerHTML =
      '<div class="slides">' + photos.map(function (p, i) {
        var src = esc(path(p.image));
        return '<figure class="slide' + (i ? "" : " is-active") + '" role="group" aria-roledescription="slide" aria-label="' + (i + 1) + " of " + n + '">' +
          '<div class="slide-frame"><img class="slide-bg" src="' + src + '" alt="" loading="lazy" decoding="async">' +
          '<img class="slide-img" src="' + src + '" alt="' + esc(p.alt || p.caption) + '" loading="lazy" decoding="async"></div>' +
          "<figcaption>" + esc(p.caption) + "</figcaption></figure>";
      }).join("") + "</div>" +
      (n > 1 ?
        '<button class="slider-arrow prev" type="button" aria-label="Previous photo">' + ICON.chevron + "</button>" +
        '<button class="slider-arrow next" type="button" aria-label="Next photo">' + ICON.chevron + "</button>" +
        '<div class="slider-dots">' + photos.map(function (p, i) {
          return '<button type="button" aria-label="Show photo ' + (i + 1) + '"' + (i ? "" : ' aria-current="true"') + "></button>";
        }).join("") + "</div>" : "") +
      '<p class="visually-hidden" aria-live="polite"></p>';
    if (n < 2) return;

    var slides = root.querySelectorAll(".slide"), dots = root.querySelectorAll(".slider-dots button"), live = root.querySelector("[aria-live]");
    function go(i) {
      current = (i + n) % n;
      slides.forEach(function (s, k) { s.classList.toggle("is-active", k === current); });
      dots.forEach(function (d, k) { if (k === current) d.setAttribute("aria-current", "true"); else d.removeAttribute("aria-current"); });
      live.textContent = "Photo " + (current + 1) + " of " + n + ": " + (photos[current].caption || "");
    }
    root.querySelector(".prev").addEventListener("click", function () { go(current - 1); });
    root.querySelector(".next").addEventListener("click", function () { go(current + 1); });
    dots.forEach(function (d, k) { d.addEventListener("click", function () { go(k); }); });
    root.addEventListener("keydown", function (e) {
      if (e.key === "ArrowLeft") go(current - 1);
      if (e.key === "ArrowRight") go(current + 1);
    });
    // Swipe on phones.
    var startX = null;
    root.addEventListener("touchstart", function (e) { startX = e.touches[0].clientX; }, { passive: true });
    root.addEventListener("touchend", function (e) {
      var dx = startX === null ? 0 : e.changedTouches[0].clientX - startX;
      if (Math.abs(dx) > 40) go(current + (dx < 0 ? 1 : -1));
      startX = null;
    });

    // Auto-advance every 4 seconds. Pauses while the mouse or keyboard focus is on the slider,
    // and stays off for visitors who asked their device for less motion.
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    var timer, paused = false;
    function restart() {
      clearInterval(timer);
      timer = setInterval(function () { if (!paused && !document.hidden) go(current + 1); }, 4000);
    }
    root.addEventListener("mouseenter", function () { paused = true; });
    root.addEventListener("mouseleave", function () { paused = false; restart(); });
    root.addEventListener("focusin", function (e) { if (e.target.matches(":focus-visible")) paused = true; }); // keyboard only, so a tapped arrow on a phone doesn't stop it
    root.addEventListener("focusout", function () { paused = false; restart(); });
    root.addEventListener("click", restart);     // a manual change gets a full 4 seconds before the next one
    root.addEventListener("touchend", restart);
    restart();
  }

  /* ---------- Projects ---------- */
  function projectHtml(p) {
    var meta = [p.type, p.year].filter(Boolean).map(esc).join(", ");
    var details = "";
    if (p.problem || list(p.approach).length || list(p.results).length || p.note) {
      details = '<details class="details"><summary>How it works</summary><div class="details-body">' +
        (p.problem ? "<div><h3>Problem</h3><p>" + esc(p.problem) + "</p></div>" : "") +
        (list(p.approach).length ? "<div><h3>What I did</h3><ul>" + list(p.approach).map(function (a) { return "<li>" + esc(a) + "</li>"; }).join("") + "</ul></div>" : "") +
        (list(p.results).length ? "<div><h3>Outcome</h3><ul>" + list(p.results).map(function (a) { return "<li>" + esc(a) + "</li>"; }).join("") + "</ul></div>" : "") +
        (p.note ? '<p class="note">' + esc(p.note) + "</p>" : "") +
        "</div></details>";
    }
    var links = list(p.links).map(function (l, i) {
      return '<a class="btn ' + (i === 0 ? "btn-primary" : "btn-plain") + ' btn-small" href="' + esc(l.url) + '"' + ext(l.url) + ">" + esc(l.label) + "</a>";
    }).join("");
    return '<li class="project" id="' + esc(p.slug) + '" data-domains="' + esc(list(p.domains).join("|")) + '"><article class="project-card">' +
      media(p.image, p.imageAlt) +
      '<div class="card-body">' +
        '<p class="card-meta">' + meta + "</p>" +
        "<h2>" + esc(p.title) + "</h2>" +
        "<p>" + esc(p.summary) + "</p>" +
        (list(p.stack).length ? '<ul class="chips" aria-label="Technologies">' + list(p.stack).map(function (s) { return "<li>" + esc(s) + "</li>"; }).join("") + "</ul>" : "") +
        details +
        (links ? '<div class="project-links">' + links + "</div>" : "") +
        (p.imageCredit ? '<p class="credit">' + esc(p.imageCredit) + "</p>" : "") +
      "</div></article></li>";
  }

  function renderProjects() {
    var projects = list(C.projects);
    fill("#project-list", projects.map(projectHtml).join(""));

    // Filter buttons, built from the domains used in projects.js
    var domains = [];
    projects.forEach(function (p) { list(p.domains).forEach(function (d) { if (domains.indexOf(d) < 0) domains.push(d); }); });
    var bar = fill("#project-filters", ["All"].concat(domains).map(function (d, i) {
      return '<button type="button" aria-pressed="' + (i === 0) + '" data-filter="' + esc(d) + '">' + esc(d) + "</button>";
    }).join(""));
    if (bar && projects.length >= 5) {
      bar.addEventListener("click", function (e) {
        var b = e.target.closest("button"); if (!b) return;
        var f = b.getAttribute("data-filter");
        bar.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
        document.querySelectorAll(".project").forEach(function (li) {
          li.hidden = f !== "All" && li.getAttribute("data-domains").split("|").indexOf(f) < 0;
        });
      });
    } else if (bar) { bar.hidden = true; }

    fill("#archive", list(C.archive).map(function (g) {
      return "<div><h3>" + esc(g.group) + "</h3><ul>" + list(g.items).map(function (it) {
        return "<li>" + (it.url ? '<a href="' + esc(it.url) + '" target="_blank" rel="noopener">' + esc(it.title) + "</a>" : "<strong>" + esc(it.title) + "</strong>") +
          "<span>" + esc(it.text) + "</span></li>";
      }).join("") + "</ul></div>";
    }).join(""));

    if (location.hash) { var t = document.getElementById(location.hash.slice(1)); if (t) t.scrollIntoView(); }
  }

  /* ---------- Publications ---------- */
  function pubRow(p) {
    return '<li class="pub-row"><span class="year">' + esc(p.year) + "</span><div>" +
      '<h3><a href="' + doiUrl(esc(p.doi)) + '" target="_blank" rel="noopener">' + esc(p.title) + "</a>" +
      (p.award ? '<span class="badge">' + esc(p.award) + "</span>" : "") + "</h3>" +
      '<p class="authors">' + authorsHtml(p.authors) + "</p>" +
      '<p class="venue">' + esc(p.venue) + (p.publisher ? ", " + esc(p.publisher) : "") + "</p></div></li>";
  }

  function renderPublications() {
    var pubs = sortedPubs();
    var scholar = (site.links || {}).scholar;
    var sb = $("#scholar-link"); if (sb && scholar) sb.href = scholar;

    fill("#all-pubs", pubs.map(pubRow).join(""));
    fill("#pub-count", pubs.length + " papers listed. The complete, current record is on Google Scholar.");

    // Structured data for search engines, built from publications.js so it never goes stale.
    var ld = document.createElement("script");
    ld.type = "application/ld+json";
    ld.textContent = JSON.stringify({ "@context": "https://schema.org", "@graph": pubs.map(function (p) {
      return { "@type": "ScholarlyArticle", headline: p.title, datePublished: String(p.year), url: doiUrl(p.doi),
        sameAs: doiUrl(p.doi), publisher: p.publisher ? { "@type": "Organization", name: p.publisher } : undefined,
        author: list(p.authors).map(function (a) { return { "@type": "Person", name: a }; }) };
    }) }).replace(/</g, "\\u003c");  // keep "</script>" in a title from closing the tag
    document.head.appendChild(ld);
  }

  /* ---------- Experience ---------- */
  function renderExperience() {
    var X = C.experience || {};
    fill("#exp-intro", esc(X.intro));
    var cv = site.cv || {};
    fill("#exp-actions",
      cv.show && cv.file ? '<a class="btn btn-primary" href="' + esc(path(cv.file)) + '" target="_blank" rel="noopener">View CV (PDF)<span class="btn-icon">' + ICON.arrow + "</span></a>" : "");

    fill("#work", list(X.work).map(function (w) {
      return '<li><p class="when">' + esc(w.dates) + "</p><div><h3>" + esc(w.role) + "</h3>" +
        '<p class="where">' + esc(w.org) + (w.place ? ", " + esc(w.place) : "") + "</p>" +
        (w.summary ? '<p class="summary">' + esc(w.summary) + "</p>" : "") +
        (list(w.points).length ? '<ul class="points">' + list(w.points).map(function (p) { return "<li>" + esc(p) + "</li>"; }).join("") + "</ul>" : "") +
        "</div></li>";
    }).join(""));

    fill("#education", list(X.education).map(function (e) {
      return '<li><p class="when">' + esc(e.dates) + "</p><div><h3>" + esc(e.degree) + "</h3>" +
        '<p class="where">' + esc(e.org) + "</p>" +
        (e.grade ? '<p class="grade">Grade ' + esc(e.grade) + "</p>" : "") +
        (e.thesis && e.thesis.title ? '<p class="note">Thesis: ' + (e.thesis.url ? '<a href="' + esc(e.thesis.url) + '"' + ext(e.thesis.url) + ">" + esc(e.thesis.title) + "</a>" : esc(e.thesis.title)) + ".</p>" : "") +
        (e.note ? '<p class="note">' + esc(e.note) + "</p>" : "") + "</div></li>";
    }).join(""));

    fill("#awards", list(X.awards).map(function (a) {
      return '<li><p class="when">' + esc(a.date) + "</p><div><h3>" +
        (a.url ? '<a href="' + esc(a.url) + '" target="_blank" rel="noopener">' + esc(a.title) + "</a>" : esc(a.title)) +
        '</h3><p class="where">' + esc(a.by) + "</p>" +
        (a.paper && a.paper.title ? '<p class="note">For “' + (a.paper.url ? '<a href="' + esc(a.paper.url) + '"' + ext(a.paper.url) + ">" + esc(a.paper.title) + "</a>" : esc(a.paper.title)) + "”.</p>" : "") +
        (a.text ? '<p class="note">' + esc(a.text) + "</p>" : "") + "</div></li>";
    }).join(""));

    fill("#skills", list(X.skills).map(function (s) {
      return "<li><h3>" + esc(s.group) + '</h3><ul class="chips">' + list(s.items).map(function (i) { return "<li>" + esc(i) + "</li>"; }).join("") + "</ul></li>";
    }).join(""));

    fill("#certs", list(X.certifications).map(function (c) { return "<li><span>" + esc(c.title) + "</span><span>" + esc(c.detail) + "</span></li>"; }).join(""));
    fill("#languages", list(X.languages).map(function (l) { return "<li><span>" + esc(l.name) + "</span><span>" + esc(l.level) + "</span></li>"; }).join(""));
  }

  renderHeader();
  renderContact();
  if (page === "home") renderHome();
  if (page === "projects") renderProjects();
  if (page === "publications") renderPublications();
  if (page === "experience") renderExperience();
})();
