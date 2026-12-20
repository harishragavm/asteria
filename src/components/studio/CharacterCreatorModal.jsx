import React, { useEffect, useRef, useState } from 'react';
import AsteriaMascot from '../mascot/AsteriaMascot';
import AuthenticatedConceptImage from './AuthenticatedConceptImage';
import {
  validateReferenceImage,
  submitConsentRecord,
  startConceptGeneration,
  fetchConceptJobStatus,
  approveConceptRecord,
  saveConceptCharacter
} from '../../services/studioService';
import {
  X,
  Upload,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  ShieldCheck,
  Trash2,
  RefreshCw,
  ArrowRight,
  Layers,
  Camera,
  Check
} from 'lucide-react';

const PHASE3_STYLES = [
  { id: 'realistic_3d', name: 'Realistic 3D', desc: 'Realistic human proportions, detailed face & natural attire' },
  { id: 'anime', name: 'Anime', desc: 'Anime facial features, clean linework & full-body design' },
  { id: 'cartoon', name: 'Cartoon', desc: 'Expressive stylized features & balanced proportions' },
  { id: 'chibi', name: 'Chibi', desc: 'Large expressive head, compact body & cute silhouette' }
];

export default function CharacterCreatorModal({ isOpen, onClose, onCharacterCreated }) {
  // Phase 3 Studio Flow Steps:
  // 1: 'upload' (Mode A Quick vs Mode B Enhanced + Phase 2 Quality Analysis + Style Selection)
  // 2: 'consent' (Explicit Rights, Privacy & Identity Disclosure + Concept Label)
  // 3: 'generating' (Live Asynchronous Full-Body Concept Generation)
  // 4: 'preview_approve' (Generated Concept Preview, Regenerate & Explicit User Approval for Phase 4)
  const [currentStep, setCurrentStep] = useState(1);
  const [creationMode, setCreationMode] = useState('quick'); // 'quick' | 'enhanced'
  const [characterStyle, setCharacterStyle] = useState('realistic_3d'); // 'realistic_3d' | 'anime' | 'cartoon' | 'chibi'
  const [categoryOverride, setCategoryOverride] = useState(null); // null | 'human' | 'cartoon' | 'animal' | 'mascot'

  // Image Upload State
  const [uploadedImages, setUploadedImages] = useState([]);
  const [validationData, setValidationData] = useState(null);
  const [isValidating, setIsValidating] = useState(false);

  // Consent State
  const [consentGranted, setConsentGranted] = useState(false);
  const [aiDisclosureAcknowledged, setAiDisclosureAcknowledged] = useState(false);
  const [noImpersonationConfirmed, setNoImpersonationConfirmed] = useState(false);
  const [consentId, setConsentId] = useState(null);

  // Phase 3 Concept Job & Approval State
  const [jobId, setJobId] = useState(null);
  const [jobStatus, setJobStatus] = useState('queued');
  const [currentStageText, setCurrentStageText] = useState('Initializing mascot concept generator...');
  const [stageIndex, setStageIndex] = useState(1);
  const [generationError, setGenerationError] = useState(null);
  const [generationErrorCode, setGenerationErrorCode] = useState(null);
  const [generationRetryable, setGenerationRetryable] = useState(true);
  const [retryAfterSeconds, setRetryAfterSeconds] = useState(0);
  const [conceptRecord, setConceptRecord] = useState(null);
  const [isApproving, setIsApproving] = useState(false);
  const [approvalError, setApprovalError] = useState(null);
  const [approvalSuccessMsg, setApprovalSuccessMsg] = useState(null);
  const [savedCharacter, setSavedCharacter] = useState(null);

  // Character Configuration State
  const [charName, setCharName] = useState('');
  const [charLanguage, setCharLanguage] = useState('English');

  // Guard refs against duplicate submissions / duplicate parent callbacks / leaked poll timers
  const isApprovingRef = useRef(false);
  const notifiedCharIdsRef = useRef(new Set());
  const pollIntervalRef = useRef(null);

  useEffect(() => {
    return () => {
      if (pollIntervalRef.current) {
        clearInterval(pollIntervalRef.current);
        pollIntervalRef.current = null;
      }
    };
  }, []);

  if (!isOpen) return null;

  // ----------------------------------------------------------------------------
  // Handle File Upload & Quality Analysis
  // ----------------------------------------------------------------------------
  const handleFileUpload = async (e) => {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;

    setIsValidating(true);
    setValidationData(null);

    const firstFile = files[0];
    const validationResult = await validateReferenceImage(firstFile);

    if (validationResult?.success && validationResult?.analysis) {
      setValidationData(validationResult.analysis);

      // Add to uploaded images with real upload data
      const newImg = {
        id: `img_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
        name: firstFile.name,
        size: firstFile.size,
        dataUrl: validationResult.analysis.data_url || URL.createObjectURL(firstFile),
        upload_data: validationResult.analysis.upload_data,
        category: validationResult.analysis.category,
        category_display: validationResult.analysis.category_display,
        tag: creationMode === 'enhanced' && uploadedImages.length > 0 ? 'Side Profile' : 'Front View'
      };

      if (creationMode === 'quick') {
        setUploadedImages([newImg]);
      } else {
        setUploadedImages((prev) => [...prev, newImg]);
      }
    } else {
      setValidationData({
        is_valid: false,
        issues: [validationResult?.error || 'Unable to process image. Please try a different photo.']
      });
    }

    setIsValidating(false);
  };

  const handleRemoveImage = (id) => {
    setUploadedImages((prev) => prev.filter((img) => img.id !== id));
    if (uploadedImages.length <= 1) {
      setValidationData(null);
    }
  };

  // ----------------------------------------------------------------------------
  // Handle Consent Submission -> Trigger Phase 3 Concept Generation
  // ----------------------------------------------------------------------------
  const handleConfirmConsent = async () => {
    if (!consentGranted || !aiDisclosureAcknowledged || !noImpersonationConfirmed) return;

    const consentRes = await submitConsentRecord({
      has_permission: consentGranted,
      is_ai_representation_acknowledged: aiDisclosureAcknowledged,
      no_impersonation_confirmed: noImpersonationConfirmed,
      data_retention_preference: 'persistent'
    });

    const activeConsentId = consentRes?.consent_id || consentId;
    if (activeConsentId) {
      setConsentId(activeConsentId);
    }

    handleStartConceptGeneration({ overrideConsentId: activeConsentId });
  };

  // ----------------------------------------------------------------------------
  // Handle Asynchronous Phase 3 Full-Body Mascot Concept Generation
  // ----------------------------------------------------------------------------
  const handleStartConceptGeneration = async ({ previousConceptId = null, overrideConsentId = null } = {}) => {
    if (pollIntervalRef.current) {
      clearInterval(pollIntervalRef.current);
      pollIntervalRef.current = null;
    }

    setCurrentStep(3);
    setGenerationError(null);
    setGenerationErrorCode(null);
    setGenerationRetryable(true);
    setRetryAfterSeconds(0);
    setApprovalError(null);
    setApprovalSuccessMsg(null);
    setSavedCharacter(null);
    setStageIndex(1);
    setJobStatus('queued');
    setCurrentStageText('Validating reference photo & Phase 2 framing analysis...');

    const jobRes = await startConceptGeneration({
      style: characterStyle,
      character_name: charName.trim() || 'My Mascot Concept',
      consent_id: overrideConsentId || consentId,
      previous_concept_id: previousConceptId,
      images: uploadedImages
    });

    if (!jobRes?.job_id) {
      setGenerationErrorCode('PROVIDER_UNAVAILABLE');
      setGenerationError(jobRes?.error || 'Failed to start mascot concept generation. Please verify backend connectivity.');
      return;
    }

    const activeJobId = jobRes.job_id;
    setJobId(activeJobId);

    let consecutiveErrors = 0;
    pollIntervalRef.current = setInterval(async () => {
      const statusRes = await fetchConceptJobStatus(activeJobId);

      if (statusRes?.job) {
        consecutiveErrors = 0;
        const job = statusRes.job;
        setJobStatus(job.status);
        setCurrentStageText(job.stage || 'Processing...');
        setStageIndex(job.stage_index || 1);

        if (job.status === 'completed' && job.concept?.preview_url && job.concept?.generated_image_id) {
          clearInterval(pollIntervalRef.current);
          pollIntervalRef.current = null;
          setConceptRecord(job.concept);
          setCurrentStep(4);
        } else if (job.status === 'completed') {
          clearInterval(pollIntervalRef.current);
          pollIntervalRef.current = null;
          setGenerationErrorCode('INVALID_OUTPUT');
          setGenerationError('Backend completed without a verified image preview artifact.');
        } else if (job.status === 'failed') {
          clearInterval(pollIntervalRef.current);
          pollIntervalRef.current = null;
          setGenerationErrorCode(job.error_code || 'GENERATION_FAILED');
          setGenerationRetryable(job.retryable !== false);
          setRetryAfterSeconds(Number(job.retry_after_seconds || 0));
          setGenerationError(job.error || 'Mascot concept generation failed on backend.');
        }
      } else {
        consecutiveErrors++;
        if (consecutiveErrors >= 6) {
          clearInterval(pollIntervalRef.current);
          pollIntervalRef.current = null;
          setGenerationErrorCode('PROVIDER_UNAVAILABLE');
          setGenerationError('Lost connection to backend while generating concept. Please try again.');
        }
      }
    }, 1000);
  };

  // ----------------------------------------------------------------------------
  // Approve Generated Concept & Persist User-Owned Character Record
  // ----------------------------------------------------------------------------
  const handleApproveConcept = async () => {
    if (!conceptRecord?.concept_id || isApprovingRef.current) return;

    isApprovingRef.current = true;
    setIsApproving(true);
    setApprovalError(null);
    setApprovalSuccessMsg(null);

    const resolvedName = charName.trim() || conceptRecord.character_name || 'ASTERIA Character';

    try {
      const approveRes = await approveConceptRecord(conceptRecord.concept_id, true, {
        characterName: resolvedName,
        language: charLanguage,
        voice: 'Warm & Lifelike',
        personality: 'Friendly & Conversational'
      });

      if (!approveRes?.success || !approveRes?.concept) {
        setApprovalError(approveRes?.error || 'Could not approve concept. Please try again.');
        return;
      }

      setConceptRecord(approveRes.concept);

      let persistedChar = approveRes.character || null;
      let alreadyExisted = Boolean(approveRes.already_exists);
      let persistError = approveRes.warning || null;

      if (!persistedChar) {
        const saveRes = await saveConceptCharacter(approveRes.concept.concept_id, {
          characterName: resolvedName,
          language: charLanguage,
          voice: 'Warm & Lifelike',
          personality: 'Friendly & Conversational'
        });
        if (saveRes?.success && saveRes?.character) {
          persistedChar = saveRes.character;
          alreadyExisted = Boolean(saveRes.already_exists);
          persistError = null;
        } else {
          persistError = saveRes?.error || persistError || 'Failed to persist character record.';
        }
      }

      if (!persistedChar) {
        setApprovalError(persistError || 'Concept approved, but saving character failed. Please try again.');
        return;
      }

      setSavedCharacter(persistedChar);
      setApprovalSuccessMsg(
        alreadyExisted
          ? `${persistedChar.name} is saved in My Characters.`
          : `${persistedChar.name} saved to My Characters!`
      );

      if (persistedChar.id && !notifiedCharIdsRef.current.has(persistedChar.id)) {
        notifiedCharIdsRef.current.add(persistedChar.id);
        onCharacterCreated?.(persistedChar);
      }
    } catch (err) {
      setApprovalError(err?.message || 'Unexpected error while saving character.');
    } finally {
      isApprovingRef.current = false;
      setIsApproving(false);
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="modal-studio-title">
      <div className="modal-card" style={{ maxWidth: currentStep === 4 ? 760 : 640 }}>
        {/* Studio Modal Header */}
        <div className="modal-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            <AsteriaMascot
              page="dashboard"
              variant="small"
              mood={currentStep === 4 ? 'celebrating' : currentStep === 3 ? 'observing' : 'welcome'}
            />
            <div>
              <h2 id="modal-studio-title" className="modal-title font-serif" style={{ fontSize: '1.45rem' }}>
                Mascot Concept Studio
              </h2>
              <p className="modal-subtitle">
                {currentStep === 1 && 'Upload reference photo, inspect Phase 2 analysis & pick mascot style'}
                {currentStep === 2 && 'Confirm authorization, privacy disclosure & character name'}
                {currentStep === 3 && 'Generating front-facing full-body mascot concept'}
                {currentStep === 4 && 'Preview full-body concept, regenerate or approve for Phase 4'}
              </p>
            </div>
          </div>

          <button
            type="button"
            className="modal-close-btn"
            onClick={onClose}
            aria-label="Close studio modal"
          >
            <X size={18} />
          </button>
        </div>

        {/* Studio Modal Body */}
        <div className="modal-body">
          {/* ================================================================
              STEP 1: UPLOAD & IMAGE QUALITY ANALYSIS
              ================================================================ */}
          {currentStep === 1 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              {/* Mode Switcher */}
              <div style={{ display: 'flex', gap: '0.5rem', background: '#F0EFEA', padding: '4px', borderRadius: '10px' }}>
                <button
                  type="button"
                  onClick={() => setCreationMode('quick')}
                  style={{
                    flex: 1,
                    padding: '0.5rem 0.75rem',
                    borderRadius: '8px',
                    fontSize: '0.8125rem',
                    fontWeight: creationMode === 'quick' ? 600 : 500,
                    background: creationMode === 'quick' ? '#FFFFFF' : 'transparent',
                    color: creationMode === 'quick' ? '#252623' : '#77786F',
                    boxShadow: creationMode === 'quick' ? '0 1px 4px rgba(0,0,0,0.06)' : 'none',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '0.4rem',
                    cursor: 'pointer'
                  }}
                >
                  <Camera size={15} />
                  <span>Mode A — Quick Creation (1 Photo)</span>
                </button>
                <button
                  type="button"
                  onClick={() => setCreationMode('enhanced')}
                  style={{
                    flex: 1,
                    padding: '0.5rem 0.75rem',
                    borderRadius: '8px',
                    fontSize: '0.8125rem',
                    fontWeight: creationMode === 'enhanced' ? 600 : 500,
                    background: creationMode === 'enhanced' ? '#FFFFFF' : 'transparent',
                    color: creationMode === 'enhanced' ? '#252623' : '#77786F',
                    boxShadow: creationMode === 'enhanced' ? '0 1px 4px rgba(0,0,0,0.06)' : 'none',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '0.4rem',
                    cursor: 'pointer'
                  }}
                >
                  <Layers size={15} />
                  <span>Mode B — Enhanced (Multi-View)</span>
                </button>
              </div>

              {/* Upload Dropzone */}
              <label
                style={{
                  border: '2px dashed var(--color-border)',
                  borderRadius: '16px',
                  padding: '2.5rem 1.5rem',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  background: 'var(--color-bg)',
                  cursor: 'pointer',
                  transition: 'border-color 180ms ease'
                }}
              >
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  multiple={creationMode === 'enhanced'}
                  onChange={handleFileUpload}
                  style={{ display: 'none' }}
                />
                <div
                  style={{
                    width: 52,
                    height: 52,
                    borderRadius: '50%',
                    background: '#EAE8E1',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: '#5E6454',
                    marginBottom: '0.75rem'
                  }}
                >
                  <Upload size={24} />
                </div>
                <strong style={{ fontSize: '0.9375rem', color: '#252623', marginBottom: '0.25rem' }}>
                  {creationMode === 'quick' ? 'Upload front reference photo' : 'Upload front & profile reference photos'}
                </strong>
                <span style={{ fontSize: '0.8125rem', color: '#77786F', textAlign: 'center', maxWidth: 360 }}>
                  PNG, JPG, or WebP up to 15MB. Clear lighting and frontal gaze yields photorealistic 3D geometry.
                </span>
              </label>

              {/* Uploaded Gallery */}
              {uploadedImages.length > 0 && (
                <div>
                  <span style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623' }}>
                    Uploaded Reference Images ({uploadedImages.length}):
                  </span>
                  <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.5rem', flexWrap: 'wrap' }}>
                    {uploadedImages.map((img) => (
                      <div
                        key={img.id}
                        style={{
                          position: 'relative',
                          width: 88,
                          height: 104,
                          borderRadius: '10px',
                          overflow: 'hidden',
                          border: '1px solid var(--color-border)',
                          boxShadow: '0 2px 6px rgba(0,0,0,0.04)'
                        }}
                      >
                        <img
                          src={img.dataUrl}
                          alt={img.name}
                          style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                        />
                        <button
                          type="button"
                          onClick={() => handleRemoveImage(img.id)}
                          style={{
                            position: 'absolute',
                            top: 4,
                            right: 4,
                            background: 'rgba(0,0,0,0.65)',
                            color: '#FFFFFF',
                            borderRadius: '50%',
                            width: 22,
                            height: 22,
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            cursor: 'pointer'
                          }}
                          title="Remove image"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Image Quality Analysis Feedback */}
              {isValidating && (
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8125rem', color: '#77786F' }}>
                  <div className="btn__spinner" style={{ width: 14, height: 14, borderTopColor: '#252623' }} />
                  <span>Analyzing resolution, lighting quality, and facial landmarks...</span>
                </div>
              )}

              {validationData && (
                <div
                  style={{
                    background: (validationData.valid ?? validationData.is_valid) ? '#F4F7F2' : '#FDF5F4',
                    border: `1px solid ${(validationData.valid ?? validationData.is_valid) ? '#DDE4D8' : '#EAD0CC'}`,
                    borderRadius: '12px',
                    padding: '1rem',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '0.5rem'
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.4rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      {(validationData.valid ?? validationData.is_valid) ? (
                        <CheckCircle2 size={18} color="#607357" />
                      ) : (
                        <AlertCircle size={18} color="#B84A3A" />
                      )}
                      <strong style={{ fontSize: '0.875rem', color: (validationData.valid ?? validationData.is_valid) ? '#384632' : '#732A20' }}>
                        {(validationData.valid ?? validationData.is_valid) ? 'Image Analysis Passed' : 'Reference Image Unsuitable'}
                      </strong>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                      {validationData.image_type && (
                        <span
                          style={{
                            fontSize: '0.72rem',
                            padding: '2px 8px',
                            borderRadius: '12px',
                            background: validationData.image_type === 'FULL_BODY'
                              ? '#DCE8D2'
                              : validationData.image_type === 'PORTRAIT'
                                ? '#E2EAF1'
                                : validationData.image_type === 'PARTIAL_BODY'
                                  ? '#FFF3CD'
                                  : '#EAE9E4',
                            color: '#252623',
                            fontWeight: 600
                          }}
                        >
                          {{
                            PORTRAIT: 'PORTRAIT — Future body inference',
                            FULL_BODY: 'FULL_BODY — Body reference visible',
                            PARTIAL_BODY: 'PARTIAL_BODY — Partial framing',
                            UNKNOWN: 'UNKNOWN — Unclassified framing'
                          }[String(validationData.image_type).toUpperCase()] || String(validationData.image_type).toUpperCase()}
                        </span>
                      )}
                      {validationData.quality_score > 0 && (
                        <span
                          style={{
                            fontSize: '0.75rem',
                            padding: '2px 8px',
                            borderRadius: '12px',
                            background: (validationData.valid ?? validationData.is_valid) ? '#E2ECD8' : '#F7D6D3',
                            color: (validationData.valid ?? validationData.is_valid) ? '#3B4D33' : '#8B2C21',
                            fontWeight: 600
                          }}
                        >
                          Score: {validationData.quality_score}/100
                        </span>
                      )}
                    </div>
                  </div>

                  {validationData.image_type && (() => {
                    const imgType = String(validationData.image_type).toUpperCase();
                    const isValid = Boolean(validationData.valid ?? validationData.is_valid);
                    const ba = validationData.body_analysis || {};
                    const missingRegions = [];
                    if (!ba.hips_visible) missingRegions.push('hips');
                    if (!ba.knees_visible) missingRegions.push('knees');
                    if (!ba.ankles_visible && !ba.legs_visible) missingRegions.push('feet/lower legs');
                    const limitationText = missingRegions.length > 0
                      ? `not clearly visible: ${missingRegions.join(', ')}`
                      : 'some body regions appear cropped';

                    let typeNote = '';
                    if (imgType === 'PORTRAIT') {
                      typeNote = isValid
                        ? 'Portrait accepted: missing body details require inference in a future generation stage.'
                        : 'Portrait framing detected, though this photo was rejected by the validation checks below.';
                    } else if (imgType === 'FULL_BODY') {
                      typeNote = isValid
                        ? 'Full-body reference accepted: head, torso, and legs are sufficiently visible.'
                        : 'Full-body framing detected, though this photo was rejected by the validation checks below.';
                    } else if (imgType === 'PARTIAL_BODY') {
                      typeNote = isValid
                        ? `Partial-body accepted with limitations (${limitationText}).`
                        : `Partial-body rejected under current validation rules (${limitationText}).`;
                    } else {
                      typeNote = 'Image cannot be classified: no recognizable human face or body landmarks could be resolved.';
                    }

                    return (
                      <p style={{ fontSize: '0.78rem', fontWeight: 500, color: '#252623', margin: 0, lineHeight: 1.4 }}>
                        {typeNote}
                      </p>
                    );
                  })()}

                  <p style={{ fontSize: '0.8125rem', color: (validationData.valid ?? validationData.is_valid) ? '#384632' : '#732A20', margin: 0, lineHeight: 1.45 }}>
                    {validationData.recommendation || validationData.feedback_summary}
                  </p>

                  {validationData.issues?.length > 0 && (
                    <ul style={{ margin: '0.15rem 0 0 1.1rem', padding: 0, fontSize: '0.78rem', color: '#8B2C21', display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
                      {validationData.issues.map((issue, i) => (
                        <li key={i}>{issue}</li>
                      ))}
                    </ul>
                  )}

                  {validationData.category_display && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem', marginTop: '0.25rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
                        <span style={{ fontSize: '0.75rem', color: '#6A6C65' }}>Classified Subject:</span>
                        <span style={{ fontSize: '0.75rem', fontWeight: 600, color: '#2B3826', background: '#DCE8D2', padding: '2px 8px', borderRadius: '10px' }}>
                          ✦ {categoryOverride ? {
                            human: 'Human Digital Character',
                            cartoon: 'Stylized Character (Illustration/Caricature)',
                            animal: 'Animal Character',
                            mascot: 'Mascot Character'
                          }[categoryOverride] : validationData.category_display}
                        </span>
                      </div>

                      {/* Manual Subject Category Selector */}
                      <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap', marginTop: '0.2rem' }}>
                        {[
                          { id: 'human', label: 'Human' },
                          { id: 'cartoon', label: 'Stylized / Caricature' },
                          { id: 'animal', label: 'Animal' },
                          { id: 'mascot', label: 'Mascot' }
                        ].map((cat) => {
                          const isActive = (categoryOverride || validationData.category) === cat.id;
                          return (
                            <button
                              key={cat.id}
                              type="button"
                              onClick={() => setCategoryOverride(cat.id)}
                              style={{
                                padding: '3px 8px',
                                fontSize: '0.6875rem',
                                borderRadius: '6px',
                                border: isActive ? '1.5px solid #252623' : '1px solid #DDE4D8',
                                background: isActive ? '#FFFFFF' : 'rgba(255,255,255,0.6)',
                                fontWeight: isActive ? 600 : 400,
                                color: isActive ? '#252623' : '#6A6D63',
                                cursor: 'pointer'
                              }}
                            >
                              {cat.label}
                            </button>
                          );
                        })}
                      </div>

                      {(validationData.face_analysis?.multiple_faces || validationData.has_multiple_subjects) && (
                        <div
                          style={{
                            background: '#FFF9E6',
                            border: '1px solid #F3DBA2',
                            borderRadius: '8px',
                            padding: '0.4rem 0.65rem',
                            fontSize: '0.75rem',
                            color: '#805D0B',
                            display: 'flex',
                            alignItems: 'center',
                            gap: '0.4rem',
                            marginTop: '0.25rem'
                          }}
                        >
                          <span>⚠ Multiple people detected. Upload a solo photo for clearest mascot reconstruction.</span>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Metrics Badges */}
                  {(validationData.quality_analysis || validationData.metrics) && (
                    <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.35rem', flexWrap: 'wrap' }}>
                      <span style={{ fontSize: '0.75rem', color: '#6A6D63' }}>
                        Resolution: <strong>{validationData.dimensions?.width || validationData.width}x{validationData.dimensions?.height || validationData.height}</strong>
                      </span>
                      <span style={{ fontSize: '0.75rem', color: '#6A6D63' }}>
                        Sharpness: <strong>{validationData.quality_analysis?.sharpness_score ?? validationData.metrics?.sharpness_score}/100</strong>
                      </span>
                      <span style={{ fontSize: '0.75rem', color: '#6A6D63' }}>
                        Brightness: <strong>{validationData.quality_analysis?.brightness_score ?? validationData.metrics?.lighting_score}/100</strong>
                      </span>
                      {validationData.quality_analysis?.contrast_score != null && (
                        <span style={{ fontSize: '0.75rem', color: '#6A6D63' }}>
                          Contrast: <strong>{validationData.quality_analysis.contrast_score}/100</strong>
                        </span>
                      )}
                      {validationData.face_analysis?.face_detected && (
                        <span style={{ fontSize: '0.75rem', color: '#6A6D63' }}>
                          Head Pose: <strong style={{ textTransform: 'capitalize' }}>{validationData.face_analysis.head_orientation}</strong>
                        </span>
                      )}
                      {validationData.segmentation_analysis?.status && (
                        <span style={{ fontSize: '0.75rem', color: validationData.segmentation_analysis.background_leakage ? '#7D6A35' : '#6A6D63' }}>
                          Segmentation: <strong style={{ textTransform: 'capitalize' }}>{validationData.segmentation_analysis.status}</strong>
                          {validationData.segmentation_analysis.background_leakage ? ' (background leakage)' : ''}
                        </span>
                      )}
                    </div>
                  )}

                  {validationData.warnings?.length > 0 && (
                    <div style={{ fontSize: '0.75rem', color: '#7D6A35', marginTop: '0.2rem' }}>
                      Tip: {validationData.warnings.join(' ')}
                    </div>
                  )}

                  <span style={{ fontSize: '0.6875rem', color: '#888981', fontStyle: 'italic', marginTop: '0.25rem' }}>
                    Note: Technical image analysis evaluates photograph quality, face visibility, and body framing only. It does not store biometric data or verify real-world identity.
                  </span>
                </div>
              )}

              {/* Phase 3 Mascot Concept Styles (4 distinct styles) */}
              <div>
                <label style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623', display: 'block', marginBottom: '0.4rem' }}>
                  Mascot Concept Style
                </label>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem' }}>
                  {PHASE3_STYLES.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setCharacterStyle(s.id)}
                      style={{
                        padding: '0.65rem 0.85rem',
                        borderRadius: '10px',
                        border: characterStyle === s.id ? '2px solid #252623' : '1px solid var(--color-border)',
                        background: characterStyle === s.id ? '#FFFFFF' : 'var(--color-bg)',
                        textAlign: 'left',
                        cursor: 'pointer',
                        transition: 'all 150ms ease',
                        boxShadow: characterStyle === s.id ? '0 2px 8px rgba(0,0,0,0.06)' : 'none'
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                        <span style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623' }}>
                          {s.name}
                        </span>
                        {characterStyle === s.id && (
                          <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#607357' }} />
                        )}
                      </div>
                      <span style={{ fontSize: '0.71875rem', color: '#77786F', display: 'block', marginTop: '0.15rem' }}>
                        {s.desc}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* ================================================================
              STEP 2: CONSENT & PRIVACY DISCLOSURE
              ================================================================ */}
          {currentStep === 2 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div
                style={{
                  background: 'var(--color-bg)',
                  border: '1px solid var(--color-border)',
                  borderRadius: '12px',
                  padding: '1.25rem',
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: '0.75rem'
                }}
              >
                <ShieldCheck size={22} color="#607357" style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <h4 style={{ fontSize: '0.9375rem', fontWeight: 600, color: '#252623', margin: 0 }}>
                    Consent & Privacy Confirmation
                  </h4>
                  <p style={{ fontSize: '0.8125rem', color: '#77786F', marginTop: '0.25rem', lineHeight: 1.5 }}>
                    ASTERIA generates AI mascot concepts and character representations from photographs. To protect privacy and prevent impersonation, please confirm:
                  </p>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.875rem' }}>
                <label style={{ display: 'flex', alignItems: 'flex-start', gap: '0.65rem', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={consentGranted}
                    onChange={(e) => setConsentGranted(e.target.checked)}
                    style={{ marginTop: 3 }}
                  />
                  <span style={{ fontSize: '0.8125rem', color: '#252623', lineHeight: 1.5 }}>
                    I confirm that I own this photograph or have explicit authorization from the subject to generate this AI mascot concept.
                  </span>
                </label>

                <label style={{ display: 'flex', alignItems: 'flex-start', gap: '0.65rem', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={aiDisclosureAcknowledged}
                    onChange={(e) => setAiDisclosureAcknowledged(e.target.checked)}
                    style={{ marginTop: 3 }}
                  />
                  <span style={{ fontSize: '0.8125rem', color: '#252623', lineHeight: 1.5 }}>
                    I acknowledge that the generated concept is an AI-generated representation, not the actual living person.
                  </span>
                </label>

                <label style={{ display: 'flex', alignItems: 'flex-start', gap: '0.65rem', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={noImpersonationConfirmed}
                    onChange={(e) => setNoImpersonationConfirmed(e.target.checked)}
                    style={{ marginTop: 3 }}
                  />
                  <span style={{ fontSize: '0.8125rem', color: '#252623', lineHeight: 1.5 }}>
                    I agree not to use this generated character for impersonation, deceptive claims, or fraudulent representation.
                  </span>
                </label>
              </div>

              {/* Preliminary Character Name Input */}
              <div style={{ borderTop: '1px solid var(--color-border)', paddingTop: '1rem' }}>
                <label style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623', display: 'block', marginBottom: '0.35rem' }}>
                  Character Name
                </label>
                <input
                  type="text"
                  className="form-field__input"
                  placeholder="e.g. Maya, David, Alexander"
                  value={charName}
                  onChange={(e) => setCharName(e.target.value)}
                  autoFocus
                />
              </div>
            </div>
          )}

          {/* ================================================================
              STEP 3: LIVE ASYNCHRONOUS CONCEPT GENERATION
              ================================================================ */}
          {currentStep === 3 && (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                padding: '2.25rem 1.5rem',
                textAlign: 'center',
                gap: '1.35rem'
              }}
            >
              {!generationError && (
                <div className="btn__spinner" style={{ width: 38, height: 38, borderWidth: 3, borderColor: '#DDE4D8', borderTopColor: '#252623' }} />
              )}
              {generationError && (
                <AlertCircle size={36} color="#B84A3A" />
              )}

              <div>
                <h3 className="font-serif" style={{ fontSize: '1.45rem', color: '#252623', margin: 0 }}>
                  {generationError
                    ? ({
                        QUOTA_EXHAUSTED: 'Free Quota Exhausted',
                        WORKER_OFFLINE: 'External GPU Worker Offline',
                        PROVIDER_TIMEOUT: 'Generation Timed Out',
                        PROVIDER_UNAVAILABLE: 'Provider Temporarily Unavailable',
                        PAYMENT_REQUIRED: 'Paid Provider Blocked',
                        AUTH_ERROR: 'Provider Authentication Failed',
                        INVALID_OUTPUT: 'Generation Failed (Invalid Output)',
                        MODEL_ERROR: 'Generation Failed',
                        GENERATION_FAILED: 'Generation Failed'
                      }[generationErrorCode] || 'Concept Generation Unavailable')
                    : 'Generating Full-Body Concept'}
                </h3>
                <p style={{ fontSize: '0.875rem', color: generationError ? '#8B2C21' : '#627052', marginTop: '0.35rem', fontWeight: 500 }}>
                  {currentStageText}
                </p>
              </div>

              {/* Multi-Stage Phase 3 Pipeline */}
              <div style={{ width: '100%', maxWidth: 440, display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                {[
                  { idx: 1, label: 'Validate Reference Photo & Phase 2 Framing' },
                  { idx: 2, label: 'Build Front-Facing A-Pose & Identity Prompt' },
                  { idx: 3, label: 'Generate Full-Body Styled Concept via AI' },
                  { idx: 4, label: 'Verify Output & Store Concept Preview' }
                ].map((s) => (
                  <div
                    key={s.idx}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.75rem',
                      padding: '0.45rem 0.75rem',
                      borderRadius: '8px',
                      background: stageIndex >= s.idx ? 'rgba(165, 174, 155, 0.15)' : 'transparent',
                      border: `1px solid ${stageIndex >= s.idx ? '#DDE4D8' : 'transparent'}`
                    }}
                  >
                    <div
                      style={{
                        width: 20,
                        height: 20,
                        borderRadius: '50%',
                        background: stageIndex > s.idx ? '#607357' : stageIndex === s.idx ? '#252623' : '#E6E5DF',
                        color: '#FFFFFF',
                        fontSize: '0.6875rem',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        fontWeight: 600
                      }}
                    >
                      {stageIndex > s.idx ? <Check size={12} /> : s.idx}
                    </div>
                    <span
                      style={{
                        fontSize: '0.8125rem',
                        color: stageIndex >= s.idx ? '#252623' : '#9E9F97',
                        fontWeight: stageIndex === s.idx ? 600 : 400
                      }}
                    >
                      {s.label}
                    </span>
                  </div>
                ))}
              </div>

              {generationError && (
                <div
                  style={{
                    width: '100%',
                    maxWidth: 460,
                    background: '#FDF5F4',
                    border: '1px solid #EAD0CC',
                    borderRadius: '10px',
                    padding: '0.85rem 1rem',
                    fontSize: '0.8125rem',
                    color: '#732A20',
                    textAlign: 'left',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '0.65rem'
                  }}
                >
                  <div>
                    <strong>{generationErrorCode || 'PROVIDER_UNAVAILABLE'}:</strong> {generationError}
                  </div>
                  {retryAfterSeconds > 0 && (
                    <div style={{ fontSize: '0.75rem', color: '#75530A', background: '#FFF9E6', border: '1px solid #F3DBA2', padding: '0.35rem 0.6rem', borderRadius: '6px' }}>
                      Cooldown active: recommended retry wait is {retryAfterSeconds >= 60 ? `${Math.ceil(retryAfterSeconds / 60)} min` : `${retryAfterSeconds}s`} (or configure an active external free GPU worker).
                    </div>
                  )}
                  <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                    {generationRetryable && (
                      <button
                        type="button"
                        onClick={() => handleStartConceptGeneration({ previousConceptId: conceptRecord?.concept_id })}
                        className="btn btn--secondary"
                        style={{ height: '2.1rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}
                      >
                        <RefreshCw size={14} />
                        <span>{retryAfterSeconds > 0 ? 'Retry Anyway' : 'Retry Generation'}</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => setCurrentStep(1)}
                      className="btn btn--secondary"
                      style={{ height: '2.1rem' }}
                    >
                      Change Photo / Style
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ================================================================
              STEP 4: FULL-BODY CONCEPT PREVIEW & USER APPROVAL
              ================================================================ */}
          {currentStep === 4 && conceptRecord && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.25rem', alignItems: 'start' }}>
              {/* Left Column: Generated Full-Body A-Pose Concept Image */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                  <span style={{ fontSize: '0.6875rem', fontWeight: 600, color: '#2B3826', background: '#DCE8D2', padding: '2px 8px', borderRadius: '10px' }}>
                    Style: {conceptRecord.style_label}
                  </span>
                  <span style={{ fontSize: '0.6875rem', fontWeight: 600, color: '#354350', background: '#E2EAF1', padding: '2px 8px', borderRadius: '10px' }}>
                    Input: {conceptRecord.image_type}
                  </span>
                  <span style={{ fontSize: '0.6875rem', fontWeight: 600, color: '#4A4B45', background: '#EFECE4', padding: '2px 8px', borderRadius: '10px' }}>
                    Attempt #{conceptRecord.generation_attempt || 1}
                  </span>
                </div>

                <div
                  style={{
                    borderRadius: '12px',
                    overflow: 'hidden',
                    border: '1px solid var(--color-border)',
                    background: '#F7F6F2',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    minHeight: 340
                  }}
                >
                  <AuthenticatedConceptImage
                    src={conceptRecord.preview_url}
                    alt={`${conceptRecord.style_label} full-body A-pose concept`}
                    style={{ width: '100%', maxHeight: 400, objectFit: 'contain', display: 'block' }}
                  />
                </div>
                <span style={{ fontSize: '0.72rem', color: '#77786F', textAlign: 'center' }}>
                  Front-facing full-body A-pose 2D concept preview (intermediate before Phase 4 3D)
                </span>
              </div>

              {/* Right Column: Reference Comparison, Disclosures & Approval Controls */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                {uploadedImages[0]?.dataUrl && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', padding: '0.6rem', background: '#F7F6F2', borderRadius: '10px', border: '1px solid var(--color-border)' }}>
                    <img
                      src={uploadedImages[0].dataUrl}
                      alt="Original reference"
                      style={{ width: 52, height: 64, objectFit: 'cover', borderRadius: '6px', border: '1px solid var(--color-border)' }}
                    />
                    <div style={{ fontSize: '0.75rem', color: '#4A4B45', lineHeight: 1.4 }}>
                      <strong style={{ display: 'block', color: '#252623' }}>Original Reference Preserved</strong>
                      <span>Ref ID: {conceptRecord.reference_image_id}</span>
                    </div>
                  </div>
                )}

                <div>
                  <label style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623', display: 'block', marginBottom: '0.3rem' }}>
                    Concept Name
                  </label>
                  <input
                    type="text"
                    className="form-field__input"
                    value={charName}
                    onChange={(e) => setCharName(e.target.value)}
                    placeholder="Character / Concept Name"
                    disabled={Boolean(savedCharacter)}
                  />
                </div>

                <div>
                  <label style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623', display: 'block', marginBottom: '0.3rem' }}>
                    Primary Language
                  </label>
                  <select
                    className="form-field__input"
                    value={charLanguage}
                    onChange={(e) => setCharLanguage(e.target.value)}
                    disabled={Boolean(savedCharacter)}
                  >
                    <option value="English">English</option>
                    <option value="Tamil">Tamil</option>
                    <option value="Tamil & English">Tamil & English</option>
                  </select>
                </div>

                {/* Inference & Identity Limitations Disclosure */}
                <div style={{ background: '#F7F6F2', border: '1px solid var(--color-border)', borderRadius: '10px', padding: '0.75rem', fontSize: '0.75rem', color: '#4A4B45', lineHeight: 1.45, display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                  <div>
                    <strong style={{ color: '#252623' }}>Reference Fidelity:</strong> {conceptRecord.inference_disclosure}
                  </div>
                  <div style={{ color: '#6A6C65' }}>
                    {conceptRecord.identity_limitation_note}
                  </div>
                  <div style={{ color: '#77786F', fontSize: '0.7rem' }}>
                    Model: {conceptRecord.model} • License: {conceptRecord.license}
                  </div>
                </div>

                {/* Approval & Persistence Status Banner */}
                {savedCharacter ? (
                  <div style={{ background: '#EEF5EA', border: '1px solid #C6DEC0', borderRadius: '10px', padding: '0.8rem', fontSize: '0.8rem', color: '#2B4223', display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontWeight: 600 }}>
                      <CheckCircle2 size={16} color="#4F6B44" />
                      <span>{approvalSuccessMsg || 'Saved to My Characters'}</span>
                    </div>
                    <span style={{ fontSize: '0.72rem' }}>
                      Character ID: {savedCharacter.id} • Concept ID: {conceptRecord.concept_id} • Status: {savedCharacter.status}
                    </span>
                  </div>
                ) : conceptRecord.approved_for_phase4 ? (
                  <div style={{ background: '#FFF9E6', border: '1px solid #F3DBA2', borderRadius: '10px', padding: '0.75rem', fontSize: '0.75rem', color: '#75530A' }}>
                    Concept approved, but not yet saved to My Characters. Click Save Character to finish.
                  </div>
                ) : (
                  <div style={{ background: '#FFF9E6', border: '1px solid #F3DBA2', borderRadius: '10px', padding: '0.75rem', fontSize: '0.75rem', color: '#75530A' }}>
                    Review this full-body A-pose concept. Approving saves this character to your account for Phase 4 3D generation.
                  </div>
                )}

                {approvalError && (
                  <div role="alert" style={{ fontSize: '0.78rem', color: '#8B2C21', background: '#FDF5F4', border: '1px solid #EAD0CC', padding: '0.55rem 0.75rem', borderRadius: '8px' }}>
                    {approvalError}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Studio Modal Footer Actions */}
        <div className="modal-footer">
          {currentStep === 1 && (
            <>
              <button type="button" className="btn btn--secondary" onClick={onClose}>
                Cancel
              </button>
              <button
                type="button"
                className="btn btn--primary"
                disabled={uploadedImages.length === 0 || !(validationData?.valid ?? validationData?.is_valid)}
                onClick={() => setCurrentStep(2)}
                style={{ borderRadius: '10px' }}
              >
                <span>Continue to Authorization</span>
                <ArrowRight size={15} />
              </button>
            </>
          )}

          {currentStep === 2 && (
            <>
              <button type="button" className="btn btn--secondary" onClick={() => setCurrentStep(1)}>
                Back to Upload
              </button>
              <button
                type="button"
                className="btn btn--primary"
                disabled={!consentGranted || !aiDisclosureAcknowledged || !noImpersonationConfirmed || !charName.trim()}
                onClick={handleConfirmConsent}
                style={{ borderRadius: '10px' }}
              >
                <Sparkles size={16} />
                <span>Generate Concept</span>
              </button>
            </>
          )}

          {currentStep === 3 && (
            <span style={{ fontSize: '0.8125rem', color: '#77786F' }}>
              {generationError ? 'Concept generation did not complete.' : `Generating ${PHASE3_STYLES.find((s) => s.id === characterStyle)?.name || 'Mascot'} full-body concept...`}
            </span>
          )}

          {currentStep === 4 && (
            <>
              <button
                type="button"
                className="btn btn--secondary"
                onClick={() => handleStartConceptGeneration({ previousConceptId: conceptRecord?.concept_id })}
                disabled={isApproving}
                style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}
              >
                <RefreshCw size={15} />
                <span>Regenerate Concept</span>
              </button>
              {savedCharacter ? (
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => {
                    setCurrentStep(1);
                    setUploadedImages([]);
                    setValidationData(null);
                    setConceptRecord(null);
                    setSavedCharacter(null);
                    setApprovalError(null);
                    setApprovalSuccessMsg(null);
                    setCharName('');
                    setCharLanguage('English');
                    onClose();
                  }}
                  style={{ borderRadius: '10px' }}
                >
                  <Check size={16} />
                  <span>Done (Saved to Characters)</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn--primary"
                  disabled={isApproving || !conceptRecord?.concept_id}
                  onClick={handleApproveConcept}
                  style={{ borderRadius: '10px' }}
                >
                  {isApproving ? (
                    <span>Saving character...</span>
                  ) : (
                    <>
                      <Check size={16} />
                      <span>{conceptRecord?.approved_for_phase4 ? 'Save to My Characters' : 'Approve & Save Character'}</span>
                    </>
                  )}
                </button>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
