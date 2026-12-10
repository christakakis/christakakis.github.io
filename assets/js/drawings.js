/*
  Placeholder drawing for projects without their own image (used by the RAG project).
  Inline SVG so it follows the site colours.
  Use it in a content file with:   image: "drawing:rag"
  Replace with a real image any time:  image: "assets/img/pubs/my-photo.webp"
*/
window.DRAWINGS = {
  /* Retrieval-augmented generation flow */
  rag: `
<svg viewBox="0 0 480 320" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
  <rect width="480" height="320" fill="var(--surface-2)"/>
  <g fill="none" stroke="var(--d-dark)" stroke-width="2" opacity=".45" stroke-linecap="round">
    <path d="M122 160 L168 160 M236 160 L276 160 M344 160 L374 160"/>
  </g>
  <path d="M58 98 L104 98 L122 116 L122 222 L58 222Z" fill="var(--surface)" stroke="var(--d-dark)" stroke-width="2.5"/>
  <g stroke="var(--d-mid)" stroke-width="5" stroke-linecap="round"><path d="M72 136 L108 136 M72 152 L104 152 M72 168 L108 168 M72 184 L96 184 M72 200 L106 200"/></g>
  <g fill="var(--surface)" stroke="var(--d-dark)" stroke-width="2.5">
    <rect x="168" y="112" width="68" height="26" rx="5"/>
    <rect x="168" y="148" width="68" height="26" rx="5" fill="var(--accent)"/>
    <rect x="168" y="184" width="68" height="26" rx="5"/>
  </g>
  <g fill="var(--d-dark)" opacity=".55">
    <circle cx="290" cy="124" r="5"/><circle cx="312" cy="138" r="5"/><circle cx="330" cy="116" r="5"/><circle cx="296" cy="196" r="5"/><circle cx="326" cy="204" r="5"/><circle cx="288" cy="176" r="5"/>
  </g>
  <circle cx="314" cy="160" r="8" fill="var(--accent-ink)"/>
  <circle cx="314" cy="160" r="26" fill="none" stroke="var(--accent-ink)" stroke-width="2" stroke-dasharray="4 5"/>
  <path d="M374 120 L432 120 Q442 120 442 130 L442 184 Q442 194 432 194 L398 194 L384 210 L386 194 L384 194 Q374 194 374 184Z" fill="var(--surface)" stroke="var(--d-dark)" stroke-width="2.5"/>
  <g stroke="var(--d-mid)" stroke-width="5" stroke-linecap="round"><path d="M388 140 L428 140 M388 156 L420 156 M388 172 L408 172"/></g>
</svg>`,
};
