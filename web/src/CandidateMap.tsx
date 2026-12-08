import { type GeoJSONSource, Map as MapLibreMap, NavigationControl } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { useEffect, useRef, useState } from 'react'
import type { FeatureCollection } from 'geojson'

// Any GeoJSON FeatureCollection of points from /candidates.
type Collection = { type: 'FeatureCollection'; features: object[] }

// Free basemap, no API key. Swap for our own tiles when we go statewide.
const STYLE_URL = 'https://tiles.openfreemap.org/styles/positron'
// Satellite: USGS National Map aerial imagery (public, no key). Most of Warren is forest,
// so crews use it for roads and access; LiDAR, not imagery, is what sees under the canopy.
const IMAGERY_TILES =
  'https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}'
// 3D: public terrain tiles (Terrarium encoding, no key), draped under the basemap.
const DEM_TILES = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'

export function CandidateMap({ data }: { data: Collection | undefined }) {
  const container = useRef<HTMLDivElement>(null)
  const map = useRef<MapLibreMap | null>(null)
  const [satellite, setSatellite] = useState(false)
  const [threeD, setThreeD] = useState(false)

  useEffect(() => {
    if (!container.current) return
    const m = new MapLibreMap({
      container: container.current,
      style: STYLE_URL,
      center: [-79.27, 41.84], // Warren County, PA
      zoom: 10,
      maxPitch: 75,
    })
    m.addControl(new NavigationControl({ visualizePitch: true }))
    m.on('load', () => {
      m.addSource('imagery', {
        type: 'raster',
        tiles: [IMAGERY_TILES],
        tileSize: 256,
        maxzoom: 16,
        attribution: 'USDA, USGS The National Map: Orthoimagery',
      })
      m.addLayer({
        id: 'imagery',
        type: 'raster',
        source: 'imagery',
        layout: { visibility: 'none' },
      })
      m.addSource('dem', {
        type: 'raster-dem',
        tiles: [DEM_TILES],
        tileSize: 256,
        maxzoom: 15,
        encoding: 'terrarium',
        attribution: 'Terrain: Mapzen / AWS Terrain Tiles',
      })
      m.addSource('candidates', {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: [] },
      })
      m.addLayer({
        id: 'candidates',
        type: 'circle',
        source: 'candidates',
        paint: {
          'circle-radius': 6,
          'circle-color': '#b45309',
          'circle-stroke-color': '#fff',
          'circle-stroke-width': 1,
        },
      })
    })
    map.current = m
    return () => m.remove()
  }, [])

  useEffect(() => {
    const m = map.current
    if (!m || !data) return
    const update = () =>
      (m.getSource('candidates') as GeoJSONSource | undefined)?.setData(data as FeatureCollection)
    if (m.isStyleLoaded()) update()
    else m.once('load', update)
  }, [data])

  useEffect(() => {
    const m = map.current
    if (!m) return
    const apply = () => m.setLayoutProperty('imagery', 'visibility', satellite ? 'visible' : 'none')
    if (m.isStyleLoaded()) apply()
    else m.once('load', apply)
  }, [satellite])

  useEffect(() => {
    const m = map.current
    if (!m) return
    const apply = () => {
      m.setTerrain(threeD ? { source: 'dem', exaggeration: 1.5 } : null)
      m.easeTo({ pitch: threeD ? 60 : 0 })
    }
    if (m.isStyleLoaded()) apply()
    else m.once('load', apply)
  }, [threeD])

  return (
    <div className="map-wrap">
      <div ref={container} className="map" />
      <div className="map-toggles">
        <button aria-pressed={satellite} onClick={() => setSatellite((v) => !v)}>
          Satellite
        </button>
        <button aria-pressed={threeD} onClick={() => setThreeD((v) => !v)}>
          3D
        </button>
      </div>
    </div>
  )
}
