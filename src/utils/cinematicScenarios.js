/**
 * ASTERIA — Phase 5.1: Cinematic Two-Character Scenarios
 * Five visually distinct anime environments sharing the same user-selected Two-Character
 * identity, conversation continuity, persistent memory ownership, and immutable AI voice.
 */

export const SCENARIO_PREF_STORAGE_PREFIX = 'asteria_cinematic_scenario_v1_';
export const DEFAULT_SCENARIO_ID = 'sunset_park_bench';

export const CINEMATIC_SCENARIOS = Object.freeze([
  Object.freeze({
    id: 'sunset_park_bench',
    title: 'Sunset Park Bench',
    shortLabel: 'Sunset Park',
    description: 'Golden sunset park, spring blossoms, and a quiet carved stone bench.',
    mood: 'Daily life • College stories • Friends',
    composition: 'sitting_bench',
    accentColor: '#E59A6C',
    skyTop: '#4A5D9E',
    skyMid: '#C77B8B',
    skyBottom: '#F5BA7A'
  }),
  Object.freeze({
    id: 'college_campus',
    title: 'College Campus Evening',
    shortLabel: 'Campus Walk',
    description: 'Warm pathway lanterns beside campus halls under a glowing twilight sky.',
    mood: 'College life • Classes • Weekend plans',
    composition: 'walking_campus',
    accentColor: '#B589D6',
    skyTop: '#2E3A6E',
    skyMid: '#7B679E',
    skyBottom: '#EFA67F'
  }),
  Object.freeze({
    id: 'cozy_study_room',
    title: 'Cozy Study Room',
    shortLabel: 'Study Room',
    description: 'Warm pendant lamps, timber bookshelves, and a shared study desk with laptop.',
    mood: 'Studies • Difficult subjects • Goals',
    composition: 'sitting_desk',
    accentColor: '#E0A85B',
    skyTop: '#2C2224',
    skyMid: '#4E372F',
    skyBottom: '#8A5D41'
  }),
  Object.freeze({
    id: 'peaceful_beach',
    title: 'Peaceful Beach',
    shortLabel: 'Peaceful Beach',
    description: 'Breezy palm silhouettes, turquoise ocean waves, and sunlit shoreline.',
    mood: 'Travel • Hobbies • Favorite places',
    composition: 'sitting_shore',
    accentColor: '#5BA4CF',
    skyTop: '#3C88D0',
    skyMid: '#7EC2E8',
    skyBottom: '#CFEBF7'
  }),
  Object.freeze({
    id: 'night_rooftop',
    title: 'Night Rooftop',
    shortLabel: 'Night Rooftop',
    description: 'Moonlit starry sky overlooking glowing city towers from a rooftop ledge.',
    mood: 'Future dreams • Life goals • Heartfelt talk',
    composition: 'sitting_rooftop',
    accentColor: '#798CF0',
    skyTop: '#0E1533',
    skyMid: '#1F2F63',
    skyBottom: '#444F8C'
  })
]);

const SCENARIO_MAP = new Map(CINEMATIC_SCENARIOS.map((s) => [s.id, s]));

/**
 * Scene-specific transparent 2D character poses generated from the canonical
 * Male Friend and Female Friend identities across all five cinematic scenarios.
 * Unknown templates or fallback cases safely resolve to /companions/<template_id>.png.
 */
export const SCENARIO_POSE_ASSETS = Object.freeze({
  male_friend: Object.freeze({
    sunset_park_bench: '/companions/male_friend_sunset_park_bench.png',
    college_campus: '/companions/male_friend_college_campus.png',
    cozy_study_room: '/companions/male_friend_cozy_study_room.png',
    peaceful_beach: '/companions/male_friend_peaceful_beach.png',
    night_rooftop: '/companions/male_friend_night_rooftop.png'
  }),
  female_friend: Object.freeze({
    sunset_park_bench: '/companions/female_friend_sunset_park_bench.png',
    college_campus: '/companions/female_friend_college_campus.png',
    cozy_study_room: '/companions/female_friend_cozy_study_room.png',
    peaceful_beach: '/companions/female_friend_peaceful_beach.png',
    night_rooftop: '/companions/female_friend_night_rooftop.png'
  })
});

export function resolveScenarioPoseAsset(templateId, scenarioId) {
  const cleanTemplate =
    typeof templateId === 'string'
      ? templateId.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '')
      : '';
  const fallbackUrl = cleanTemplate ? `/companions/${cleanTemplate}.png` : null;
  const cleanScenario = normalizeScenarioId(scenarioId);
  const scenarioUrl = SCENARIO_POSE_ASSETS[cleanTemplate]?.[cleanScenario] || null;
  return {
    imageUrl: scenarioUrl || fallbackUrl,
    fallbackUrl,
    hasDedicatedPose: Boolean(scenarioUrl),
    scenarioId: cleanScenario,
    templateId: cleanTemplate
  };
}

export function normalizeScenarioId(scenarioId) {
  if (typeof scenarioId !== 'string') return DEFAULT_SCENARIO_ID;
  const clean = scenarioId.trim().toLowerCase();
  return SCENARIO_MAP.has(clean) ? clean : DEFAULT_SCENARIO_ID;
}

export function getCinematicScenario(scenarioId) {
  return SCENARIO_MAP.get(normalizeScenarioId(scenarioId)) || CINEMATIC_SCENARIOS[0];
}

export function getScenarioStorageKey(userId = null) {
  const cleanUser = String(userId || 'guest')
    .trim()
    .replace(/[^a-zA-Z0-9_-]/g, '')
    .slice(0, 64);
  return `${SCENARIO_PREF_STORAGE_PREFIX}${cleanUser || 'guest'}`;
}

export function readCachedScenarioPreference(userId = null, explicitStorage = undefined) {
  const storage =
    explicitStorage !== undefined
      ? explicitStorage
      : typeof window !== 'undefined'
        ? window.localStorage
        : null;
  if (!storage || typeof storage.getItem !== 'function') {
    return DEFAULT_SCENARIO_ID;
  }
  try {
    return normalizeScenarioId(storage.getItem(getScenarioStorageKey(userId)));
  } catch {
    return DEFAULT_SCENARIO_ID;
  }
}

export function writeCachedScenarioPreference(userId = null, scenarioId = DEFAULT_SCENARIO_ID, explicitStorage = undefined) {
  const storage =
    explicitStorage !== undefined
      ? explicitStorage
      : typeof window !== 'undefined'
        ? window.localStorage
        : null;
  if (!storage || typeof storage.setItem !== 'function') {
    return false;
  }
  try {
    storage.setItem(getScenarioStorageKey(userId), normalizeScenarioId(scenarioId));
    return true;
  } catch {
    return false;
  }
}
