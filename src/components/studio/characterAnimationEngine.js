import * as THREE from 'three';

export const SUPPORTED_ANIMATION_STATES = [
  'idle',
  'listening',
  'thinking',
  'speaking',
  'greeting',
  'waving'
];

export const NAMED_FACIAL_MORPH_TARGETS = [
  'jawOpen',
  'mouthOpen',
  'mouthSmile',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeBlink'
];

const STATE_CLIP_ALIASES = {
  idle: ['idle', 'stand', 'breathing'],
  listening: ['listening', 'listen', 'attentive'],
  thinking: ['thinking', 'think', 'ponder'],
  speaking: ['speaking', 'speak', 'talking', 'talk'],
  greeting: ['greeting', 'greet', 'hello', 'welcome', 'bow'],
  waving: ['waving', 'wave']
};

export function clamp01(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0;
  if (num < 0) return 0;
  if (num > 1) return 1;
  return num;
}

function isNonNumericMorphName(name) {
  return typeof name === 'string' && name.trim().length > 0 && !/^\d+$/.test(name.trim());
}

/**
 * Resolves the best matching AnimationClip from gltf.animations for a canonical state.
 * Never fabricates clips; returns null if no matching clip exists (or falls back to idle clip when available).
 */
export function resolveClipForState(clips, state, { fallbackToIdle = true } = {}) {
  if (!Array.isArray(clips) || clips.length === 0) return null;
  const validClips = clips.filter((c) => c && Array.isArray(c.tracks) && c.tracks.length > 0);
  if (validClips.length === 0) return null;

  const targetState = String(state || 'idle').toLowerCase().trim();
  const candidates = STATE_CLIP_ALIASES[targetState] || [targetState];

  // 1. Exact name match (case-insensitive)
  for (const alias of candidates) {
    const exact = validClips.find((c) => String(c.name || '').toLowerCase().trim() === alias);
    if (exact) return exact;
  }

  // 2. Substring match on clip name
  for (const alias of candidates) {
    const partial = validClips.find((c) => String(c.name || '').toLowerCase().includes(alias));
    if (partial) return partial;
  }

  // 3. Optional fallback strictly to an actual idle clip if requested state has no clip
  if (fallbackToIdle && targetState !== 'idle') {
    return resolveClipForState(validClips, 'idle', { fallbackToIdle: false });
  }

  return null;
}

/**
 * Inspects a loaded glTF scene and animations array, reporting actual verified rig/morph capabilities.
 */
export function inspectModelCapabilities(root, animations = []) {
  let meshCount = 0;
  const boneSet = new Set();
  const namedMorphSet = new Set();
  const morphMeshes = [];
  let hasLegacyUnnamedMorphTargets = false;

  if (root && typeof root.traverse === 'function') {
    root.traverse((child) => {
      if (child.isMesh) {
        meshCount += 1;

        if (child.isSkinnedMesh && child.skeleton && Array.isArray(child.skeleton.bones)) {
          for (const bone of child.skeleton.bones) {
            if (bone) boneSet.add(bone);
          }
        }

        const influences = child.morphTargetInfluences;
        const dict = child.morphTargetDictionary;
        if (Array.isArray(influences) && influences.length > 0) {
          const dictKeys = dict && typeof dict === 'object' ? Object.keys(dict) : [];
          const realNames = dictKeys.filter(isNonNumericMorphName);
          if (realNames.length > 0) {
            for (const name of realNames) namedMorphSet.add(name);
          } else {
            hasLegacyUnnamedMorphTargets = true;
          }
          morphMeshes.push({
            mesh: child,
            dictionary: dict && typeof dict === 'object' ? dict : null,
            hasNamedTargets: realNames.length > 0,
            controlledIndices: new Set()
          });
        }
      }
    });
  }

  const bones = Array.from(boneSet);
  const hasSkeleton = bones.length > 0;
  const boneCount = bones.length;

  const validClips = Array.isArray(animations)
    ? animations.filter((c) => c && Array.isArray(c.tracks) && c.tracks.length > 0)
    : [];
  const animationClipNames = validClips.map((c) => c.name || 'unnamed');
  const supportedAnimationStates = SUPPORTED_ANIMATION_STATES.filter((st) =>
    Boolean(resolveClipForState(validClips, st, { fallbackToIdle: false }))
  );

  const morphTargetNames = Array.from(namedMorphSet).sort();
  const hasNamedFacialTarget = NAMED_FACIAL_MORPH_TARGETS.some((name) => namedMorphSet.has(name));
  const hasBlinkMorph =
    namedMorphSet.has('eyeBlinkLeft') ||
    namedMorphSet.has('eyeBlinkRight') ||
    namedMorphSet.has('eyeBlink');

  const headBone = hasSkeleton ? findBoneByPatterns(bones, ['head', 'neck']) : null;
  const spineBone = hasSkeleton ? findBoneByPatterns(bones, ['chest', 'upperchest', 'spine2', 'spine1', 'spine']) : null;

  return {
    meshCount,
    hasSkeleton,
    boneCount,
    animationCount: validClips.length,
    animationClipNames,
    supportedAnimationStates,
    hasMorphTargets: morphMeshes.length > 0,
    morphTargetNames,
    hasLegacyUnnamedMorphTargets,
    supportsFacialAnimation: hasNamedFacialTarget,
    supportsSkeletalAnimation: hasSkeleton && validClips.length > 0,
    proceduralCapabilities: {
      canBlink: hasBlinkMorph,
      canMoveHead: Boolean(headBone),
      canBreathe: Boolean(spineBone)
    },
    _internal: {
      bones,
      morphMeshes,
      validClips,
      headBone,
      spineBone
    }
  };
}

function findBoneByPatterns(bones, patterns) {
  for (const pat of patterns) {
    const exact = bones.find((b) => String(b.name || '').toLowerCase() === pat);
    if (exact) return exact;
  }
  for (const pat of patterns) {
    const partial = bones.find((b) => String(b.name || '').toLowerCase().includes(pat));
    if (partial) return partial;
  }
  return null;
}

/**
 * Strips non-serializable internal Three.js references before exposing capabilities to React callers.
 */
export function toPublicRigCapabilities(capabilities) {
  if (!capabilities) return null;
  const { _internal, ...publicCaps } = capabilities;
  return publicCaps;
}

/**
 * Creates a Three.js AnimationMixer controller ONLY when valid animation clips exist.
 * Supports smooth cross-fade transitions across canonical states and clean resource disposal.
 */
export function createAnimationMixerController(root, validClips = []) {
  if (!root || !Array.isArray(validClips) || validClips.length === 0) {
    return null;
  }

  const mixer = new THREE.AnimationMixer(root);
  const actionsByClip = new Map();
  let activeAction = null;
  let activeClip = null;
  let currentState = null;

  const getOrCreateAction = (clip) => {
    if (!actionsByClip.has(clip)) {
      const action = mixer.clipAction(clip);
      actionsByClip.set(clip, action);
    }
    return actionsByClip.get(clip);
  };

  const setState = (nextState, { fadeSeconds = 0.28 } = {}) => {
    const normalized = String(nextState || 'idle').toLowerCase().trim();
    const targetClip = resolveClipForState(validClips, normalized, { fallbackToIdle: true });
    if (!targetClip) {
      if (activeAction) {
        activeAction.stop();
        activeAction = null;
        activeClip = null;
      }
      currentState = normalized;
      return false;
    }

    if (targetClip === activeClip && activeAction && activeAction.isRunning()) {
      currentState = normalized;
      return true;
    }

    const nextAction = getOrCreateAction(targetClip);
    nextAction.enabled = true;
    nextAction.reset();

    if (activeAction && activeAction !== nextAction) {
      activeAction.crossFadeTo(nextAction, fadeSeconds, true);
      nextAction.play();
    } else {
      nextAction.fadeIn(fadeSeconds).play();
    }

    activeAction = nextAction;
    activeClip = targetClip;
    currentState = normalized;
    return true;
  };

  const stopAll = () => {
    mixer.stopAllAction();
    activeAction = null;
    activeClip = null;
  };

  const update = (delta) => {
    if (activeAction && Number.isFinite(delta) && delta > 0) {
      mixer.update(Math.min(delta, 0.1));
    }
  };

  const dispose = () => {
    mixer.stopAllAction();
    mixer.uncacheRoot(root);
    actionsByClip.clear();
    activeAction = null;
    activeClip = null;
  };

  return {
    mixer,
    setState,
    stopAll,
    update,
    dispose,
    getActiveState: () => currentState,
    getActiveClipName: () => activeClip?.name || null,
    hasActiveClip: () => Boolean(activeAction && activeAction.isRunning())
  };
}

/**
 * Creates a procedural bone micro-animation controller strictly when a valid skeleton exists.
 * Stores original rest rotations so bones never accumulate drift and cleanly reset on dispose.
 */
export function createProceduralRigController(capabilities) {
  const internal = capabilities?._internal;
  if (!capabilities?.hasSkeleton || !internal) {
    return null;
  }

  const headBone = internal.headBone || null;
  const spineBone = internal.spineBone || null;
  if (!headBone && !spineBone) {
    return null;
  }

  const headRest = headBone ? headBone.rotation.clone() : null;
  const spineRest = spineBone ? spineBone.rotation.clone() : null;
  let clockPhase = 0;

  const update = (delta, state = 'idle', { suppressWhenClipActive = false } = {}) => {
    if (suppressWhenClipActive || !Number.isFinite(delta) || delta <= 0) {
      return;
    }
    clockPhase += Math.min(delta, 0.1);

    if (spineBone && spineRest) {
      // Gentle breathing along spine/chest pitch (~0.28 Hz)
      const breath = Math.sin(clockPhase * 1.75) * 0.015;
      spineBone.rotation.set(spineRest.x + breath, spineRest.y, spineRest.z);
    }

    if (headBone && headRest) {
      const normalized = String(state || 'idle').toLowerCase();
      let yaw = Math.sin(clockPhase * 0.65) * 0.025;
      let pitch = Math.sin(clockPhase * 1.1) * 0.012;

      if (normalized === 'listening') {
        pitch += 0.03;
        yaw = Math.sin(clockPhase * 0.9) * 0.018;
      } else if (normalized === 'thinking') {
        pitch -= 0.04;
        yaw = 0.05 + Math.sin(clockPhase * 0.5) * 0.015;
      } else if (normalized === 'speaking') {
        pitch += Math.sin(clockPhase * 2.4) * 0.022;
        yaw = Math.sin(clockPhase * 1.3) * 0.03;
      }

      headBone.rotation.set(headRest.x + pitch, headRest.y + yaw, headRest.z);
    }
  };

  const resetPose = () => {
    if (headBone && headRest) headBone.rotation.copy(headRest);
    if (spineBone && spineRest) spineBone.rotation.copy(spineRest);
  };

  return {
    update,
    resetPose,
    dispose: resetPose
  };
}

/**
 * Applies facial morph targets strictly by name using morphTargetDictionary,
 * with safe 0..1 clamping, periodic blink when named blink targets exist,
 * optional speechAmplitude/visemeWeights hooks, and legacy 3-morph fallback compatibility.
 */
export function updateFacialMorphTargets(
  capabilities,
  {
    delta = 0,
    blinkTimerRef = null,
    expression = 'neutral',
    speechAmplitude = null,
    visemeWeights = null,
    isSpeaking = false,
    simulatingSpeech = false,
    legacyElapsed = 0
  } = {}
) {
  const morphMeshes = capabilities?._internal?.morphMeshes;
  if (!Array.isArray(morphMeshes) || morphMeshes.length === 0) {
    return;
  }

  // Advance periodic blink envelope (only computed once per frame)
  let blinkWeight = 0;
  if (capabilities.proceduralCapabilities?.canBlink && blinkTimerRef) {
    blinkTimerRef.current = (blinkTimerRef.current + Math.max(0, Math.min(delta, 0.1))) % 3.8;
    const t = blinkTimerRef.current;
    if (t > 3.62) {
      // Smooth 180ms blink pulse (0 -> 1 -> 0)
      blinkWeight = Math.sin(((t - 3.62) / 0.18) * Math.PI);
    }
  }

  const smileWeight = expression === 'smile' ? 0.65 : 0.0;
  const hasExplicitAmplitude = typeof speechAmplitude === 'number' && Number.isFinite(speechAmplitude);
  const clampedAmp = hasExplicitAmplitude ? clamp01(speechAmplitude) : 0;

  for (const entry of morphMeshes) {
    const influences = entry.mesh?.morphTargetInfluences;
    const dict = entry.dictionary;
    if (!Array.isArray(influences)) continue;

    if (entry.hasNamedTargets && dict) {
      const updates = {};

      if ('eyeBlinkLeft' in dict) updates.eyeBlinkLeft = clamp01(blinkWeight);
      if ('eyeBlinkRight' in dict) updates.eyeBlinkRight = clamp01(blinkWeight);
      if ('eyeBlink' in dict) updates.eyeBlink = clamp01(blinkWeight);
      if ('mouthSmile' in dict) updates.mouthSmile = clamp01(smileWeight);

      if (hasExplicitAmplitude) {
        if ('jawOpen' in dict) updates.jawOpen = clampedAmp;
        if ('mouthOpen' in dict) updates.mouthOpen = clampedAmp;
      } else {
        // Reset our mouth targets to 0 unless explicitly driven by visemeWeights below
        if ('jawOpen' in dict) updates.jawOpen = 0;
        if ('mouthOpen' in dict) updates.mouthOpen = 0;
      }

      if (visemeWeights && typeof visemeWeights === 'object') {
        for (const [visemeName, rawVal] of Object.entries(visemeWeights)) {
          if (visemeName in dict) {
            updates[visemeName] = clamp01(rawVal);
          }
        }
      }

      // Reset previously controlled viseme keys that dropped out of visemeWeights
      for (const prevName of entry.controlledIndices) {
        if (!(prevName in updates) && prevName in dict) {
          influences[dict[prevName]] = 0;
        }
      }
      entry.controlledIndices.clear();

      for (const [targetName, val] of Object.entries(updates)) {
        const idx = dict[targetName];
        if (typeof idx === 'number' && idx >= 0 && idx < influences.length) {
          influences[idx] = clamp01(val);
          entry.controlledIndices.add(targetName);
        }
      }
    } else if (!entry.hasNamedTargets && influences.length >= 3) {
      // Legacy unnamed 3-morph fallback (backward compatibility for pre-Phase D parameterized meshes)
      if (isSpeaking || simulatingSpeech) {
        influences[0] = clamp01(Math.max(0, Math.sin(legacyElapsed * 12.0) * 0.7 + Math.sin(legacyElapsed * 6.0) * 0.3));
        influences[1] = clamp01(0.35 + Math.sin(legacyElapsed * 2.0) * 0.15);
        influences[2] = Math.sin(legacyElapsed * 1.5) > 0.94 ? 1.0 : 0.0;
      } else {
        influences[0] = 0.0;
        influences[1] = expression === 'smile' ? 0.6 : 0.2;
        influences[2] = Math.sin(legacyElapsed * 1.2) > 0.96 ? 1.0 : 0.0;
      }
    }
  }
}
