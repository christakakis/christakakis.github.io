# christakakis.github.io

Personal portfolio of Panagiotis Christakakis. Plain HTML, CSS and JavaScript: no build step, no dependencies. GitHub Pages serves the files as they are.

## How to update the site

All text lives in four files in the `content/` folder. You never need to touch the HTML or CSS to change what the site says.

| To change… | Edit |
|---|---|
| Welcome text, about, facts, "Areas of expertise", contact text, links, CV button | `content/site.js` |
| Projects and the archive list | `content/projects.js` |
| Publications | `content/publications.js` |
| Work, education, awards, skills, languages | `content/experience.js` |

Each file starts with a comment explaining its fields.

### Add a publication

1. Open `content/publications.js`.
2. Copy an existing `{ ... },` block and paste it at the top of the list.
3. Change `title`, `authors`, `venue`, `publisher`, `year` and `doi`. The DOI link, the year sorting and the bold on your own name are handled for you.
4. Optional: `award: "Best Paper Award"` adds a badge.

### Add a project

1. Open `content/projects.js`.
2. Copy a `{ ... },` block in `CONTENT.projects` and edit it.
3. `featured: true` also puts it on the Home page (keep it to about four).
4. `domains` drive the filter buttons on the Projects page; a new domain name creates a new button.
5. For the image, use a picture, e.g. `image: "assets/img/pubs/your-file.webp"`. Add `imageCredit` when the figure comes from a paper (CC BY needs it).

To remove anything, delete its whole `{ ... },` block. If something disappears after an edit, a comma or quote is usually missing: compare with the block above it.

### Common switches in `content/site.js`

- `cv.show: true` shows the "View CV (PDF)" button, which opens the PDF in a new tab. Put the PDF at `cv/Panagiotis_Christakakis_CV.pdf` first.
- `availability.show: true` shows the "Open to AI/ML engineering roles" line on the Home page.

### Change the hero photo

Replace `assets/img/hero/panagiotis.webp` with a new cut-out portrait: transparent background, flat bottom edge, about 900 px wide (WebP or PNG). If the file name changes, update `hero.photo` in `content/site.js`.

## Preview on your computer

From this folder, run:

```
py -m http.server 8000
```

then open http://localhost:8000. (Double-clicking `index.html` does not work: the pages use paths that start at the site root.)

## Publish

Upload or push the changed files to the `main` branch of `christakakis/christakakis.github.io` (Settings → Pages publishes from `main`, folder `/ (root)`). The live site updates within a minute or two. The `.nojekyll` file tells GitHub to serve the files as they are.

## Structure

```
index.html        Home (christakakis.github.io/)
experience/       index.html → christakakis.github.io/experience/
projects/         index.html → christakakis.github.io/projects/
publications/     index.html → christakakis.github.io/publications/
404.html          shown for unknown addresses
content/          ← everything you edit
assets/css/       style.css (colours are at the top)
assets/js/        main.js (builds the pages), drawings.js (the RAG project drawing)
assets/img/       hero photo, paper figures, icons, share image
assets/fonts/     Figtree (SIL Open Font License)
cv/               public CV PDF
```

## Credits

Paper figures on the Projects page are reused from open-access MDPI articles under CC BY 4.0, credited on each card. Typeface: Figtree by Erik Kennedy, SIL Open Font License.

## Search engines (SEO)

- Each page has its own `<title>`, description, canonical link and share tags in its `<head>`. To add a page, make a new folder with an `index.html` (copy one of the others), then add its address to `sitemap.xml`.
- `sitemap.xml` lists the pages; update `<lastmod>` when a page changes a lot. `robots.txt` allows everything and points to the sitemap.
- Structured data: the Home page describes you as a Person (in `index.html`); the Publications page adds each paper automatically from `publications.js`.
- Share image: `assets/img/og-image.jpg` (1200×630). It is what LinkedIn, X and messengers show when someone shares a link.
