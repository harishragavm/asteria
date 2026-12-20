import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RotateCcw, Play, Pause, Box, AlertCircle, RefreshCw } from 'lucide-react';
import { getStoredToken } from '../../services/apiClient';
import {
  createAnimationMixerController,
  createProceduralRigController,
  inspectModelCapabilities,
  toPublicRigCapabilities,
  updateFacialMorphTargets
} from './characterAnimationEngine';

export default function CharacterViewer3D({
  modelUrl = null,
  characterName = '3D Digital Human',
  isSpeaking = false,
  animationState = 'idle',
  speechAmplitude = null,
  visemeWeights = null,
  expression = 'neutral',
  onRigCapabilities = null,
  height = '420px',
  className = ''
}) {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const rendererRef = useRef(null);
  const cameraRef = useRef(null);
  const defaultCamZRef = useRef(2.5);
  const controlsRef = useRef(null);
  const modelRef = useRef(null);
  const capabilitiesRef = useRef(null);
  const mixerControllerRef = useRef(null);
  const proceduralRigRef = useRef(null);
  const blinkTimerRef = useRef(0);
  const animFrameRef = useRef(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [isWireframe, setIsWireframe] = useState(false);
  const [simulatingSpeech] = useState(false);
  const [reloadTrigger, setReloadTrigger] = useState(0);

  const resolveEffectiveState = (stateVal, speakingFlag) => {
    const clean = String(stateVal || 'idle').toLowerCase().trim();
    if (speakingFlag && clean === 'idle') return 'speaking';
    return clean || 'idle';
  };

  // Sync live state to refs for uninterrupted 60FPS animation loop
  const autoRotateRef = useRef(autoRotate);
  useEffect(() => { autoRotateRef.current = autoRotate; }, [autoRotate]);

  const isSpeakingRef = useRef(isSpeaking);
  useEffect(() => { isSpeakingRef.current = isSpeaking; }, [isSpeaking]);

  const simulatingSpeechRef = useRef(simulatingSpeech);
  useEffect(() => { simulatingSpeechRef.current = simulatingSpeech; }, [simulatingSpeech]);

  const expressionRef = useRef(expression);
  useEffect(() => { expressionRef.current = expression; }, [expression]);

  const speechAmplitudeRef = useRef(speechAmplitude);
  useEffect(() => { speechAmplitudeRef.current = speechAmplitude; }, [speechAmplitude]);

  const visemeWeightsRef = useRef(visemeWeights);
  useEffect(() => { visemeWeightsRef.current = visemeWeights; }, [visemeWeights]);

  const effectiveStateRef = useRef(resolveEffectiveState(animationState, isSpeaking));
  useEffect(() => {
    const nextState = resolveEffectiveState(animationState, isSpeaking);
    effectiveStateRef.current = nextState;
    if (mixerControllerRef.current) {
      mixerControllerRef.current.setState(nextState);
    }
  }, [animationState, isSpeaking]);

  const onRigCapabilitiesRef = useRef(onRigCapabilities);
  useEffect(() => { onRigCapabilitiesRef.current = onRigCapabilities; }, [onRigCapabilities]);

  // ----------------------------------------------------------------------------
  // Initialize Three.js Scene, Camera, Lights, OrbitControls & Load GLB
  // ----------------------------------------------------------------------------
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    // Clear previous children
    while (container.firstChild) {
      container.removeChild(container.firstChild);
    }

    const width = container.clientWidth || 400;
    const heightPx = parseInt(height, 10) || 420;

    // 1. Scene
    const scene = new THREE.Scene();
    sceneRef.current = scene;
    scene.background = new THREE.Color(0xF7F6F2); // Warm ivory background matching ASTERIA

    // 2. Camera
    const camera = new THREE.PerspectiveCamera(40, width / heightPx, 0.1, 100);
    camera.position.set(0, 0.05, 2.5);
    cameraRef.current = camera;

    // 3. WebGL Renderer with antialiasing
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    renderer.setSize(width, heightPx);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    rendererRef.current = renderer;
    container.appendChild(renderer.domElement);

    // 4. OrbitControls (Smooth mouse rotation & zoom)
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 1.1;
    controls.maxDistance = 4.5;
    controls.maxPolarAngle = Math.PI / 1.7;
    controls.minPolarAngle = Math.PI / 6;
    controls.target.set(0, 0, 0);
    controlsRef.current = controls;

    // 5. Studio 3-Point Lighting
    const ambientLight = new THREE.AmbientLight(0xFFF9F0, 1.4);
    scene.add(ambientLight);

    const keyLight = new THREE.DirectionalLight(0xFFFFFF, 2.0);
    keyLight.position.set(2.5, 3.0, 3.5);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xE2EBF5, 1.0);
    fillLight.position.set(-2.5, 1.0, 2.0);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xFFEAA7, 1.5);
    rimLight.position.set(0, 2.5, -3.0);
    scene.add(rimLight);

    // Ground Contact Shadow Disc
    const shadowGeo = new THREE.PlaneGeometry(1.6, 1.6);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x252623,
      transparent: true,
      opacity: 0.07,
      depthWrite: false
    });
    const shadowDisc = new THREE.Mesh(shadowGeo, shadowMat);
    shadowDisc.rotation.x = -Math.PI / 2;
    shadowDisc.position.y = -1.15;
    scene.add(shadowDisc);

    // 6. Load Actual 3D Model Asset (.glb)
    let isDisposed = false;

    const cleanupAnimationControllers = () => {
      if (mixerControllerRef.current) {
        mixerControllerRef.current.dispose();
        mixerControllerRef.current = null;
      }
      if (proceduralRigRef.current) {
        proceduralRigRef.current.dispose();
        proceduralRigRef.current = null;
      }
      capabilitiesRef.current = null;
    };

    if (!modelUrl) {
      cleanupAnimationControllers();
      onRigCapabilitiesRef.current?.(null);
      setLoading(false);
      setError(null);
      return () => {
        isDisposed = true;
      };
    }

    setLoading(true);
    setError(null);

    const loader = new GLTFLoader();
    const token = getStoredToken();
    if (token) {
      loader.setRequestHeader({ Authorization: `Bearer ${token}` });
    }
    loader.setWithCredentials(true);
    loader.load(
      modelUrl,
      (gltf) => {
        if (isDisposed) return;

        cleanupAnimationControllers();

        const root = gltf.scene;
        modelRef.current = root;

        // Traverse mesh nodes for PBR texture colorSpace & wireframe initialization
        root.traverse((child) => {
          if (child.isMesh) {
            child.castShadow = true;
            child.receiveShadow = true;
            if (child.material) {
              if (child.material.map) {
                child.material.map.colorSpace = THREE.SRGBColorSpace;
                child.material.map.anisotropy = 8;
              }
              child.material.needsUpdate = true;
            }
          }
        });

        // Inspect actual skeletal, animation clip, and morph-target capabilities
        const caps = inspectModelCapabilities(root, gltf.animations || []);
        capabilitiesRef.current = caps;

        const mixerCtrl = createAnimationMixerController(root, caps._internal.validClips);
        mixerControllerRef.current = mixerCtrl;
        if (mixerCtrl) {
          mixerCtrl.setState(effectiveStateRef.current);
        }

        proceduralRigRef.current = createProceduralRigController(caps);
        onRigCapabilitiesRef.current?.(toPublicRigCapabilities(caps));

        // Center and scale model appropriately with full-body framing
        const box = new THREE.Box3().setFromObject(root);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        root.position.sub(center);

        // Position ground contact shadow cleanly right below the character's feet/base
        shadowDisc.position.y = -(size.y / 2) - 0.02;
        const shadowScale = Math.max(0.8, Math.max(size.x, size.z) * 1.1);
        shadowDisc.scale.set(shadowScale, shadowScale, 1);

        // Auto-fit camera framing based on character geometry dimensions
        const maxDim = Math.max(size.x, size.y, size.z);
        if (maxDim > 0 && camera) {
          const fov = camera.fov * (Math.PI / 180);
          let targetZ = Math.abs((maxDim / 2) / Math.tan(fov / 2)) * 1.45;
          targetZ = Math.max(targetZ, 1.8);
          defaultCamZRef.current = targetZ;
          camera.position.set(0, 0.05, targetZ);
          if (controls) {
            controls.maxDistance = targetZ * 3.0;
            controls.minDistance = 0.4;
            controls.update();
          }
          camera.updateProjectionMatrix();
        }

        scene.add(root);
        setLoading(false);
        setError(null);
      },
      undefined,
      (err) => {
        if (isDisposed) return;
        cleanupAnimationControllers();
        onRigCapabilitiesRef.current?.(null);
        console.error('CharacterViewer3D: Failed to load GLB model from URL:', modelUrl, err);
        setLoading(false);
        setError(`Unable to load 3D model asset (${modelUrl}). Verify the backend server is running.`);
      }
    );

    // 7. Render Animation Loop (60 FPS)
    const clock = new THREE.Clock();

    const animate = () => {
      if (isDisposed) return;
      animFrameRef.current = requestAnimationFrame(animate);

      const delta = clock.getDelta();
      const elapsed = clock.getElapsedTime();

      // Smooth Turntable Auto-Rotation
      if (autoRotateRef.current && modelRef.current) {
        modelRef.current.rotation.y += delta * 0.45;
      }

      // AnimationMixer update (only active when GLB contains valid animation clips)
      const mixerCtrl = mixerControllerRef.current;
      if (mixerCtrl) {
        mixerCtrl.update(delta);
      }

      // Procedural breathing & head micro-motion (only when valid skeleton exists & no active clip drives bones)
      if (proceduralRigRef.current) {
        proceduralRigRef.current.update(delta, effectiveStateRef.current, {
          suppressWhenClipActive: Boolean(mixerCtrl && mixerCtrl.hasActiveClip())
        });
      }

      // Named facial morph targets, blinking, speaking hooks, and legacy fallback
      if (capabilitiesRef.current?.hasMorphTargets) {
        updateFacialMorphTargets(capabilitiesRef.current, {
          delta,
          blinkTimerRef,
          expression: expressionRef.current,
          speechAmplitude: speechAmplitudeRef.current,
          visemeWeights: visemeWeightsRef.current,
          isSpeaking: isSpeakingRef.current,
          simulatingSpeech: simulatingSpeechRef.current,
          legacyElapsed: elapsed
        });
      }

      controls.update();
      renderer.render(scene, camera);
    };

    animate();

    // 8. Resize Observer
    const handleResize = () => {
      if (!container || !renderer) return;
      const w = container.clientWidth;
      const h = parseInt(height, 10) || 420;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    // Cleanup on unmount or modelUrl change
    return () => {
      isDisposed = true;
      resizeObserver.disconnect();
      if (animFrameRef.current) {
        cancelAnimationFrame(animFrameRef.current);
        animFrameRef.current = null;
      }
      cleanupAnimationControllers();
      if (modelRef.current) {
        modelRef.current.traverse((child) => {
          if (child.isMesh) {
            if (child.geometry) child.geometry.dispose();
            if (child.material) {
              const mats = Array.isArray(child.material) ? child.material : [child.material];
              for (const m of mats) {
                if (m.map) m.map.dispose();
                m.dispose?.();
              }
            }
          }
        });
        modelRef.current = null;
      }
      shadowGeo.dispose();
      shadowMat.dispose();
      if (controlsRef.current) {
        controlsRef.current.dispose();
        controlsRef.current = null;
      }
      if (rendererRef.current) {
        rendererRef.current.dispose();
        if (container.contains(rendererRef.current.domElement)) {
          container.removeChild(rendererRef.current.domElement);
        }
        rendererRef.current = null;
      }
    };
  }, [modelUrl, height, reloadTrigger]);

  // Handle wireframe toggle
  useEffect(() => {
    if (!modelRef.current) return;
    modelRef.current.traverse((child) => {
      if (child.isMesh && child.material) {
        child.material.wireframe = isWireframe;
      }
    });
  }, [isWireframe]);

  // Camera reset handler
  const handleResetCamera = () => {
    if (cameraRef.current) {
      cameraRef.current.position.set(0, 0.05, defaultCamZRef.current);
      cameraRef.current.updateProjectionMatrix();
    }
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
    if (modelRef.current) {
      modelRef.current.rotation.set(0, 0, 0);
    }
  };

  return (
    <div
      className={`character-viewer-3d-container ${className}`}
      style={{
        position: 'relative',
        width: '100%',
        height,
        background: '#F7F6F2',
        borderRadius: '16px',
        overflow: 'hidden',
        border: '1px solid var(--color-border)',
        boxShadow: 'inset 0 2px 6px rgba(0,0,0,0.02)'
      }}
    >
      {/* 3D Canvas Mount Point */}
      <div ref={mountRef} style={{ width: '100%', height: '100%' }} />

      {/* Empty State when no modelUrl is passed */}
      {!modelUrl && !loading && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '0.5rem',
            padding: '2rem',
            textAlign: 'center',
            background: 'rgba(247, 246, 242, 0.95)'
          }}
        >
          <Box size={32} style={{ color: '#A0A29C' }} />
          <h4 style={{ margin: 0, fontSize: '0.9375rem', fontWeight: 600, color: 'var(--color-text-main)' }}>
            No 3D Model Loaded
          </h4>
          <p style={{ margin: 0, fontSize: '0.8125rem', color: 'var(--color-text-secondary)', maxWidth: 300 }}>
            Generate a 3D digital human character from a photograph to inspect it here.
          </p>
        </div>
      )}

      {/* Loading Overlay */}
      {loading && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            background: 'rgba(247, 246, 242, 0.88)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '0.75rem',
            zIndex: 10
          }}
        >
          <div className="btn__spinner" style={{ width: 28, height: 28, borderColor: '#A5AE9B', borderTopColor: '#252623' }} />
          <span style={{ fontSize: '0.8125rem', color: '#77786F', fontWeight: 500 }}>
            Streaming 3D digital human geometry & textures...
          </span>
        </div>
      )}

      {/* Error Banner with Retry Button (Never displays silent dummy!) */}
      {error && (
        <div
          style={{
            position: 'absolute',
            top: 12,
            left: 12,
            right: 12,
            background: '#FDF2F2',
            border: '1px solid #F8B4B4',
            padding: '0.75rem 1rem',
            borderRadius: '10px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '0.75rem',
            zIndex: 15
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8125rem', color: '#9B1C1C' }}>
            <AlertCircle size={16} style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => setReloadTrigger((prev) => prev + 1)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.35rem',
              background: '#9B1C1C',
              color: '#FFFFFF',
              border: 'none',
              borderRadius: '6px',
              padding: '4px 8px',
              fontSize: '0.75rem',
              fontWeight: 500,
              cursor: 'pointer'
            }}
          >
            <RefreshCw size={12} />
            <span>Retry</span>
          </button>
        </div>
      )}

      {/* Top Header Badge */}
      {modelUrl && (
        <div
          style={{
            position: 'absolute',
            top: 14,
            left: 16,
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            pointerEvents: 'none',
            zIndex: 5
          }}
        >
          <span
            style={{
              background: 'rgba(255, 255, 255, 0.9)',
              border: '1px solid var(--color-border)',
              padding: '3px 10px',
              borderRadius: '20px',
              fontSize: '0.6875rem',
              fontWeight: 600,
              color: '#252623',
              backdropFilter: 'blur(4px)'
            }}
          >
            ✦ 3D NEURAL CHARACTER
          </span>
          <span style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623' }}>
            {characterName}
          </span>
        </div>
      )}

      {/* Interactive 3D Controls Toolbar */}
      {modelUrl && !error && (
        <div
          style={{
            position: 'absolute',
            bottom: 14,
            left: '50%',
            transform: 'translateX(-50%)',
            display: 'flex',
            alignItems: 'center',
            gap: '0.4rem',
            background: 'rgba(255, 255, 255, 0.92)',
            border: '1px solid var(--color-border)',
            padding: '4px 6px',
            borderRadius: '12px',
            boxShadow: '0 4px 16px rgba(0,0,0,0.06)',
            backdropFilter: 'blur(8px)',
            zIndex: 5
          }}
        >
          {/* Reset Camera */}
          <button
            type="button"
            onClick={handleResetCamera}
            title="Reset Camera (Center View)"
            style={{
              padding: '6px',
              borderRadius: '6px',
              color: '#55564E',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              border: 'none',
              background: 'transparent',
              cursor: 'pointer'
            }}
          >
            <RotateCcw size={15} />
          </button>

          {/* Turntable Auto-Rotate Toggle */}
          <button
            type="button"
            onClick={() => setAutoRotate((prev) => !prev)}
            title={autoRotate ? 'Pause Turntable' : 'Play Turntable'}
            style={{
              padding: '6px',
              borderRadius: '6px',
              color: autoRotate ? '#252623' : '#77786F',
              background: autoRotate ? 'rgba(165, 174, 155, 0.2)' : 'transparent',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              border: 'none',
              cursor: 'pointer'
            }}
          >
            {autoRotate ? <Pause size={15} /> : <Play size={15} />}
          </button>

          {/* Wireframe Geometry Inspection Toggle */}
          <button
            type="button"
            onClick={() => setIsWireframe((prev) => !prev)}
            title={isWireframe ? 'View Textures' : 'Inspect 3D Wireframe Geometry'}
            style={{
              padding: '6px',
              borderRadius: '6px',
              color: isWireframe ? '#252623' : '#77786F',
              background: isWireframe ? 'rgba(165, 174, 155, 0.25)' : 'transparent',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              border: 'none',
              cursor: 'pointer'
            }}
          >
            <Box size={15} />
          </button>
        </div>
      )}
    </div>
  );
}
