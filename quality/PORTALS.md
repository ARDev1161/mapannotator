# Physical passage fixtures

`portal_fixtures.json` is the editable reference. It defines two rooms,
explicit door spans in cell coordinates and the accepted spans for a
circular robot of radius **0.30 m** at **0.05 m/pixel**. The two doors in
one fixture are separate expected portals, even though they connect the
same room pair. These small fixtures are not a universal clearance planner.

The build of the normal CLI is unchanged. The quality-only build records
one actual shared-face midpoint per emitted passage, in world coordinates,
then confirms that the passage count and reported widths agree with the
independent graph dump. The evaluator projects witnesses to the original
raster and checks disk clearance in a local corridor, with occupied and
unknown cells treated as blocked. It matches one prediction per reference
portal and reports every missing and extra edge. A different opening and
duplicate claims cannot make a blocked door pass.

On the synthetic CI job, `results/portals/portal_report.json` stores the
coordinates, widths, clearance result, extras and misses. The default
diagnostic run records failures without silencing them; transparent
`strict` workflow runs fail the gate for any extra, missing, or
nonrepeatable portal. IPA has no matching portal annotations and is
**not assessed** here.

To reproduce after building the temporary CLI with both instruments:

```sh
python3 quality/portal_acceptance.py --binary /path/to/mapannotator --out /tmp/map-portals
# Add --strict to enforce the six reference cases.
```
