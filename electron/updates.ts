// Studio publishes X.Y.Z and X.Y.Z-beta.N. Stable clients ignore prereleases.
function version(tag: string) {
  const match = /^v?(\d+)\.(\d+)\.(\d+)(?:-beta\.(\d+))?$/.exec(tag)
  if (!match) return null
  return [...match.slice(1,4).map(Number), match[4] ? Number(match[4]) : Infinity]
}

export function newerTag(current: string, releases: unknown): string | null {
  let best = version(current)
  if (!best || !Array.isArray(releases)) throw new Error('Invalid release information')
  const stable = best[3] === Infinity
  let tag = null
  for (const release of releases) {
    if (release?.draft || typeof release?.tag_name !== 'string') continue
    const candidate = version(release.tag_name)
    if (!candidate || (stable && (release.prerelease || candidate[3] !== Infinity))) continue
    for (let i=0; i<4; i++) {
      if (candidate[i] === best[i]) continue
      if (candidate[i] > best[i]) {
        best = candidate
        tag = release.tag_name
      }
      break
    }
  }
  return tag
}

export async function checkUpdates(current: string) {
  const res = await fetch('https://api.github.com/repos/researchim-ai/models-at-home/releases?per_page=50', {
    signal: AbortSignal.timeout(10000), headers: {'User-Agent':'Models-at-Home-Studio'},
  })
  if (!res.ok) throw new Error('Release lookup failed: ' + res.status)
  return newerTag(current, await res.json())
}
