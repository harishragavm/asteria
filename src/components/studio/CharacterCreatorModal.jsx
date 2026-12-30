import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  RefreshCw,
  Sparkles,
  X
} from 'lucide-react';
import {
  createCompanionFromTemplate,
  fetchCompanionTemplates
} from '../../services/studioService';

const LANGUAGE_OPTIONS = [
  { id: 'Auto', label: 'Auto (English / தமிழ் / Thanglish)' },
  { id: 'English', label: 'English' },
  { id: 'Tamil', label: 'Tamil (தமிழ்)' },
  { id: 'Thanglish', label: 'Thanglish' }
];

const MAX_NAME_LENGTH = 60;

export default function CharacterCreatorModal({
  isOpen,
  onClose,
  onCharacterCreated,
  defaultLanguage = 'Auto',
  initialTemplateId = null
}) {
  const [templates, setTemplates] = useState([]);
  const [loadingTemplates, setLoadingTemplates] = useState(false);
  const [loadError, setLoadError] = useState(null);

  const [selectedTemplateId, setSelectedTemplateId] = useState('');
  const [companionName, setCompanionName] = useState('');
  const [language, setLanguage] = useState('Auto');

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState(null);

  const isSubmittingRef = useRef(false);
  const notifiedIdsRef = useRef(new Set());

  const loadCatalog = async (preferredTemplateId = null) => {
    setLoadingTemplates(true);
    setLoadError(null);
    const res = await fetchCompanionTemplates();
    if (res.success && res.templates.length > 0) {
      setTemplates(res.templates);
      setSelectedTemplateId((prev) => {
        if (preferredTemplateId && res.templates.some((t) => t.template_id === preferredTemplateId)) {
          return preferredTemplateId;
        }
        return res.templates.some((t) => t.template_id === prev) ? prev : res.templates[0].template_id;
      });
    } else {
      setTemplates([]);
      setLoadError(res.error || 'Could not load companion catalog.');
    }
    setLoadingTemplates(false);
  };

  useEffect(() => {
    if (!isOpen) return;
    setSubmitError(null);
    setCompanionName('');
    setLanguage(defaultLanguage || 'Auto');
    loadCatalog(initialTemplateId);
  }, [isOpen, defaultLanguage, initialTemplateId]);

  if (!isOpen) return null;

  const selectedTemplate = templates.find((t) => t.template_id === selectedTemplateId) || null;
  const trimmedName = companionName.trim();
  const isNameTooLong = trimmedName.length > MAX_NAME_LENGTH;
  const canSubmit =
    Boolean(selectedTemplate) &&
    trimmedName.length > 0 &&
    !isNameTooLong &&
    !isSubmitting &&
    !loadingTemplates;

  const handleCreateCompanion = async (e) => {
    e?.preventDefault();
    if (isSubmittingRef.current) return;

    if (!selectedTemplate) {
      setSubmitError('Please select one of the five companions.');
      return;
    }
    if (!trimmedName) {
      setSubmitError('Please enter a name for your AI friend.');
      return;
    }
    if (trimmedName.length > MAX_NAME_LENGTH) {
      setSubmitError(`Companion name must be ${MAX_NAME_LENGTH} characters or fewer.`);
      return;
    }

    isSubmittingRef.current = true;
    setIsSubmitting(true);
    setSubmitError(null);

    try {
      const created = await createCompanionFromTemplate({
        templateId: selectedTemplate.template_id,
        name: trimmedName,
        language
      });

      if (created?.id && !notifiedIdsRef.current.has(created.id)) {
        notifiedIdsRef.current.add(created.id);
        onCharacterCreated?.(created);
      }

      setCompanionName('');
      setLanguage('Auto');
      onClose?.();
    } catch (err) {
      if (err?.status === 401) {
        setSubmitError('Your session expired. Please sign in again before adding a companion.');
      } else {
        setSubmitError(err?.message || 'Unable to create companion right now. Please try again.');
      }
    } finally {
      isSubmittingRef.current = false;
      setIsSubmitting(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="choose-friend-modal-title"
    >
      <div className="modal-card" style={{ maxWidth: 960, width: '95vw' }}>
        <div className="modal-header">
          <div>
            <h2
              id="choose-friend-modal-title"
              className="modal-title font-serif"
              style={{ fontSize: '1.5rem' }}
            >
              Choose your Friend
            </h2>
            <p className="modal-subtitle">
              Select one of ASTERIA&apos;s five anime AI companions and give them a personal name.
            </p>
          </div>

          <button
            type="button"
            className="modal-close-btn"
            onClick={onClose}
            disabled={isSubmitting}
            aria-label="Close companion selector"
          >
            <X size={18} />
          </button>
        </div>

        <form onSubmit={handleCreateCompanion}>
          <div className="modal-body" style={{ gap: '1.35rem' }}>
            {loadingTemplates ? (
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  padding: '3rem 1rem',
                  gap: '0.75rem',
                  color: '#6A6D63'
                }}
              >
                <div
                  className="btn__spinner"
                  style={{ width: 28, height: 28, borderTopColor: '#252623' }}
                />
                <span style={{ fontSize: '0.875rem' }}>Loading companion friends...</span>
              </div>
            ) : loadError ? (
              <div
                role="alert"
                style={{
                  background: '#FDF5F4',
                  border: '1px solid #EAD0CC',
                  borderRadius: '12px',
                  padding: '1.25rem',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '1rem',
                  flexWrap: 'wrap',
                  color: '#732A20',
                  fontSize: '0.875rem'
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                  <AlertCircle size={18} color="#B84A3A" />
                  <span>{loadError}</span>
                </div>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={loadCatalog}
                  style={{ height: '2.2rem', borderRadius: '8px' }}
                >
                  <RefreshCw size={14} />
                  <span>Retry</span>
                </button>
              </div>
            ) : (
              <>
                <div
                  className="companion-templates-grid"
                  role="radiogroup"
                  aria-label="Predefined anime AI companions"
                >
                  {templates.map((tpl) => {
                    const isSelected = tpl.template_id === selectedTemplateId;
                    return (
                      <button
                        key={tpl.template_id}
                        type="button"
                        role="radio"
                        aria-checked={isSelected}
                        data-template-id={tpl.template_id}
                        onClick={() => {
                          setSelectedTemplateId(tpl.template_id);
                          setSubmitError(null);
                        }}
                        className={`companion-template-card ${
                          isSelected ? 'companion-template-card--selected' : ''
                        }`}
                      >
                        {isSelected && (
                          <span className="companion-template-card__check" aria-hidden="true">
                            <Check size={13} />
                          </span>
                        )}

                        <div className="companion-template-card__art">
                          <img src={tpl.image_url} alt={tpl.label} />
                        </div>

                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: '0.35rem',
                            marginBottom: '0.25rem'
                          }}
                        >
                          <strong style={{ fontSize: '0.9375rem', color: '#252623' }}>
                            {tpl.label}
                          </strong>
                          <span
                            style={{
                              fontSize: '0.65rem',
                              fontWeight: 600,
                              textTransform: 'uppercase',
                              letterSpacing: '0.05em',
                              padding: '2px 7px',
                              borderRadius: '999px',
                              background: '#E8ECE3',
                              color: '#384632'
                            }}
                          >
                            {tpl.category}
                          </span>
                        </div>

                        <p
                          style={{
                            margin: 0,
                            fontSize: '0.76rem',
                            color: '#55564E',
                            lineHeight: 1.4
                          }}
                        >
                          {tpl.default_personality}
                        </p>
                      </button>
                    );
                  })}
                </div>

                {selectedTemplate && (
                  <div
                    style={{
                      background: '#F7F6F2',
                      border: '1px solid var(--color-border)',
                      borderRadius: '14px',
                      padding: '1.15rem 1.25rem',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '0.9rem'
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: '0.75rem',
                        flexWrap: 'wrap'
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <Sparkles size={16} color="#5B6E52" aria-hidden="true" />
                        <strong style={{ fontSize: '0.9375rem', color: '#252623' }}>
                          Selected: {selectedTemplate.label}
                        </strong>
                      </div>
                      <span style={{ fontSize: '0.78rem', color: '#627052', fontWeight: 500 }}>
                        {selectedTemplate.default_personality}
                      </span>
                    </div>

                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                        gap: '0.9rem'
                      }}
                    >
                      <div>
                        <div
                          style={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'baseline',
                            marginBottom: '0.35rem'
                          }}
                        >
                          <label
                            htmlFor="companion-custom-name"
                            style={{ fontSize: '0.8125rem', fontWeight: 600, color: '#252623' }}
                          >
                            Companion Name
                          </label>
                          <span style={{ fontSize: '0.72rem', color: '#77786F' }}>
                            {trimmedName.length}/{MAX_NAME_LENGTH}
                          </span>
                        </div>
                        <input
                          id="companion-custom-name"
                          type="text"
                          className="form-field__input"
                          placeholder="e.g. Spidy, Arjun, Mia, Kiki"
                          value={companionName}
                          onChange={(e) => {
                            setCompanionName(e.target.value);
                            if (submitError) setSubmitError(null);
                          }}
                          maxLength={MAX_NAME_LENGTH}
                        />
                        <span
                          style={{
                            display: 'block',
                            fontSize: '0.72rem',
                            color: '#6A6D63',
                            marginTop: '0.3rem'
                          }}
                        >
                          This is your AI friend&apos;s name (separate from your account profile name).
                        </span>
                      </div>

                      <div>
                        <label
                          htmlFor="companion-language-select"
                          style={{
                            display: 'block',
                            fontSize: '0.8125rem',
                            fontWeight: 600,
                            color: '#252623',
                            marginBottom: '0.35rem'
                          }}
                        >
                          Conversation Language
                        </label>
                        <select
                          id="companion-language-select"
                          className="form-field__input"
                          value={language}
                          onChange={(e) => setLanguage(e.target.value)}
                        >
                          {LANGUAGE_OPTIONS.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                  </div>
                )}

                {submitError && (
                  <div
                    role="alert"
                    style={{
                      background: '#FDF5F4',
                      border: '1px solid #EAD0CC',
                      borderRadius: '10px',
                      padding: '0.7rem 0.9rem',
                      fontSize: '0.8125rem',
                      color: '#8B2C21',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}
                  >
                    <AlertCircle size={16} color="#B84A3A" style={{ flexShrink: 0 }} />
                    <span>{submitError}</span>
                  </div>
                )}
              </>
            )}
          </div>

          <div className="modal-footer">
            <button
              type="button"
              className="btn btn--secondary"
              onClick={onClose}
              disabled={isSubmitting}
            >
              Cancel
            </button>
            <button
              type="submit"
              className="btn btn--primary"
              disabled={!canSubmit}
              style={{ borderRadius: '10px' }}
            >
              <Check size={16} />
              <span>{isSubmitting ? 'Creating Companion...' : 'Create Companion'}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
