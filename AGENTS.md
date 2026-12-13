# Instructions for AI contributors

Read README.md and AI_HANDOFF.md before changing the app. README.md is the operating guide; AI_HANDOFF.md records the current state and the user's outstanding goals.

## Product goal

Help the user build IntelMap Live into a polished, professional global intelligence workspace with a correct 3D Earth, source-backed reporting, useful conflict and organized-crime coverage, and transparent data freshness. The user wants coverage across every continent, relevant reporting in local languages with translations where practical, and links to related media. The interface currently uses English. The user has asked to continue until the work is complete.

## Non-negotiable data handling

- Keep source, publication/update time, collection/check time, cadence, status, license/attribution, and geographic precision visible wherever the data supports them.
- Never present a publisher's country or coverage centroid as the location of an incident. Those are publisher-coverage markers. Event markers require coordinates from an event-level source and must show that source's location/date precision.
- Separate event records, source reporting, analysis, and country-level risk indicators. Label each as its actual type. A news story about a battle is not an independently verified event record.
- Keep the source language and original link when translating. Machine translations support discovery and require human verification for operational decisions.
- Preserve prior known-good snapshots and expose stale/unavailable status if a refresh fails. Never give stale data a newly current event timestamp.
- Treat casualties, drug seizures, conflict classifications, and aggregate risk scores as source-attributed figures, not independently confirmed facts.
- Link to publisher media instead of copying it unless rights and attribution are explicit. Keep license and credit attached to any media that is published.
- Do not commit access tokens, passwords, or API credentials. Put required credentials in the local environment or a hosting secret store.

## Implementation rules

- Follow the existing standard-library Python snapshot pattern in newsroom.py, conflicts.py, and earthquakes.py. Validate source hosts, dates, schemas, coordinates, payload sizes, and freshness. Retain last successful data on errors.
- Preserve the existing report feed, UCDP conflict layer, USGS earthquakes, theme switch, watchlist, accessibility, mobile layout, and GitHub Pages flow while extending the product.
- Add a source only after verifying its official endpoint, dates, geographic fields, terms, and realistic refresh schedule. Do not call a feed live unless its refresh cadence supports that claim.
- Keep editorial sources in the source directory and label their perspective/role. Prefer primary data for map events; use expert analysis as context in the wire.
- For a new event source, implement provenance and event details alongside the ingestion, then add its separate snapshot, status display, map style/legend, filters and accessible details. Do not merge unlike event counts into UCDP clusters.
- Keep the globe geographically north-up. The canvas texture upload in web/globe.js must retain gl.UNPACK_FLIP_Y_WEBGL = 0: mesh v=0 maps to the canvas top/north row. Check continents, not only marker placement, after touching globe projection, texture upload, or input rotation.
- Run the relevant offline suite and static validation when the user asks for tests or when validating an implementation. Useful commands are in AI_HANDOFF.md and README.md.
- Keep AI_HANDOFF.md current when significant implementation, source, or deployment status changes.

## Collaboration and communication

The user often writes in Spanish; respond in Spanish unless the user asks otherwise. Keep progress concrete and concise. Continue authorized work without asking again for routine implementation decisions. Ask only when a genuine external dependency blocks progress, such as an account/API credential, or when an action would publish or irreversibly change something beyond the user's authorization.
