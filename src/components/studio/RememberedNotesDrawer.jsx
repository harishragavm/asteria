import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  BookmarkCheck,
  Check,
  Clock,
  Pencil,
  Sparkles,
  Trash2,
  X
} from 'lucide-react';
import {
  MAX_FACT_EDIT_CHARS,
  formatExpiryBadge,
  formatMemoryCategory,
  formatMemoryErrorMessage,
  partitionMemoryFactItems,
  validateFactEditInput
} from '../../utils/companionMemory';

/**
 * Compact, accessible slide-over drawer displaying one companion's tiered memories:
 * Long-term memories and Active temporary context, with inline edit/delete and Clear All.
 */
export default function RememberedNotesDrawer({
  isOpen = false,
  onClose,
  characterName = 'ASTERIA',
  factItems = [],
  fallbackFacts = [],
  messagesCount = 0,
  isLoading = false,
  memoryError = null,
  onUpdateFact = null,
  onDeleteFact = null,
  onClearAllMemory = null,
  isClearingMemory = false
}) {
  const [editingFactId, setEditingFactId] = useState(null);
  const [draftText, setDraftText] = useState('');
  const [editError, setEditError] = useState(null);
  const [isSavingEdit, setIsSavingEdit] = useState(false);

  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingFactId, setDeletingFactId] = useState(null);
  const [actionError, setActionError] = useState(null);

  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const closeButtonRef = useRef(null);

  const { longTerm, shortTerm, totalCount } = partitionMemoryFactItems(factItems, fallbackFacts);

  useEffect(() => {
    if (!isOpen) {
      setEditingFactId(null);
      setDraftText('');
      setEditError(null);
      setConfirmDeleteId(null);
      setActionError(null);
      setConfirmClearAll(false);
      return undefined;
    }

    const focusTimer = setTimeout(() => {
      closeButtonRef.current?.focus?.();
    }, 0);

    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        if (editingFactId !== null && !isSavingEdit) {
          setEditingFactId(null);
          setEditError(null);
        } else if (confirmDeleteId !== null) {
          setConfirmDeleteId(null);
        } else if (confirmClearAll) {
          setConfirmClearAll(false);
        } else {
          onClose?.();
        }
      }
    };

    if (typeof window !== 'undefined') {
      window.addEventListener('keydown', handleKeyDown);
      return () => {
        clearTimeout(focusTimer);
        window.removeEventListener('keydown', handleKeyDown);
      };
    }

    return () => clearTimeout(focusTimer);
  }, [isOpen, editingFactId, isSavingEdit, confirmDeleteId, confirmClearAll, onClose]);

  if (!isOpen) {
    return null;
  }

  const startEdit = (item) => {
    if (!item?.id || isSavingEdit || deletingFactId !== null) return;
    setConfirmDeleteId(null);
    setConfirmClearAll(false);
    setActionError(null);
    setEditError(null);
    setEditingFactId(item.id);
    setDraftText(item.fact_text || '');
  };

  const cancelEdit = () => {
    if (isSavingEdit) return;
    setEditingFactId(null);
    setDraftText('');
    setEditError(null);
  };

  const submitEdit = async (e, item) => {
    e?.preventDefault();
    if (!item?.id || isSavingEdit || typeof onUpdateFact !== 'function') return;

    const check = validateFactEditInput(draftText);
    if (!check.valid) {
      setEditError(check.error);
      return;
    }

    if (check.value === String(item.fact_text || '').trim()) {
      setEditingFactId(null);
      setEditError(null);
      return;
    }

    setIsSavingEdit(true);
    setEditError(null);
    setActionError(null);

    try {
      const res = await onUpdateFact(item.id, check.value);
      if (res?.success) {
        setEditingFactId(null);
        setDraftText('');
        setEditError(null);
      } else {
        setEditError(formatMemoryErrorMessage(res?.error, 'Could not update this note. Previous text kept.'));
      }
    } catch (err) {
      setEditError(formatMemoryErrorMessage(err?.message, 'Could not reach server. Previous text kept.'));
    } finally {
      setIsSavingEdit(false);
    }
  };

  const handleConfirmDelete = async (factId) => {
    if (!factId || deletingFactId !== null || typeof onDeleteFact !== 'function') return;
    setDeletingFactId(factId);
    setActionError(null);
    try {
      const res = await onDeleteFact(factId);
      if (res?.success) {
        setConfirmDeleteId(null);
        if (editingFactId === factId) {
          setEditingFactId(null);
          setDraftText('');
        }
      } else {
        setActionError(formatMemoryErrorMessage(res?.error, 'Could not delete that memory note. Please try again.'));
      }
    } catch (err) {
      setActionError(formatMemoryErrorMessage(err?.message, 'Network error while deleting note.'));
    } finally {
      setDeletingFactId(null);
    }
  };

  const handleConfirmClearAll = async () => {
    if (isClearingMemory || typeof onClearAllMemory !== 'function') return;
    setActionError(null);
    try {
      const res = await onClearAllMemory();
      if (res?.success) {
        setConfirmClearAll(false);
        setEditingFactId(null);
        setConfirmDeleteId(null);
      } else if (res && res.success === false) {
        setActionError(formatMemoryErrorMessage(res.error, 'Could not clear companion memory.'));
      }
    } catch (err) {
      setActionError(formatMemoryErrorMessage(err?.message, 'Unable to clear memory right now.'));
    }
  };

  const renderMemoryCard = (item, isTemporary) => {
    const isEditing = editingFactId === item.id;
    const isConfirmingDelete = confirmDeleteId === item.id;
    const isDeleting = deletingFactId === item.id;
    const canMutate = Boolean(item.id) && !item.readOnly;
    const expiryLabel = isTemporary ? formatExpiryBadge(item.expires_at) : null;

    return (
      <li key={item.id ?? item.fact_key ?? item.fact_text} className="memory-note-card">
        <div className="memory-note-card__meta">
          <span className="memory-note-badge">{formatMemoryCategory(item.category)}</span>
          {item.source === 'user_edited' && (
            <span className="memory-note-badge memory-note-badge--edited">Edited</span>
          )}
          {expiryLabel && (
            <span className="memory-note-badge memory-note-badge--expiry">
              <Clock size={11} aria-hidden="true" />
              <span>{expiryLabel}</span>
            </span>
          )}
        </div>

        {isEditing ? (
          <form onSubmit={(e) => submitEdit(e, item)} className="memory-note-edit-form">
            <label htmlFor={`memory-edit-${item.id}`} className="sr-only">
              Edit remembered note
            </label>
            <textarea
              id={`memory-edit-${item.id}`}
              className="memory-note-textarea"
              value={draftText}
              onChange={(e) => {
                setDraftText(e.target.value);
                if (editError) setEditError(null);
              }}
              disabled={isSavingEdit}
              rows={2}
              maxLength={MAX_FACT_EDIT_CHARS + 40}
              aria-label="Edit remembered note text"
            />
            <div className="memory-note-edit-footer">
              <span className="memory-note-charcount">
                {draftText.trim().length}/{MAX_FACT_EDIT_CHARS}
              </span>
              <div style={{ display: 'flex', gap: '0.4rem' }}>
                <button
                  type="button"
                  className="btn btn--secondary memory-mini-btn"
                  onClick={cancelEdit}
                  disabled={isSavingEdit}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn--primary memory-mini-btn"
                  disabled={isSavingEdit}
                >
                  <Check size={12} aria-hidden="true" />
                  <span>{isSavingEdit ? 'Saving...' : 'Save'}</span>
                </button>
              </div>
            </div>
            {editError && (
              <p className="memory-inline-error" role="alert">
                {editError}
              </p>
            )}
          </form>
        ) : (
          <>
            <p className="memory-note-card__text">{item.fact_text}</p>
            {canMutate && !isConfirmingDelete && (
              <div className="memory-note-card__actions">
                {typeof onUpdateFact === 'function' && (
                  <button
                    type="button"
                    className="memory-icon-btn"
                    onClick={() => startEdit(item)}
                    disabled={isDeleting || isClearingMemory}
                    aria-label={`Edit note: ${item.fact_text}`}
                    title="Edit note"
                  >
                    <Pencil size={13} aria-hidden="true" />
                    <span>Edit</span>
                  </button>
                )}
                {typeof onDeleteFact === 'function' && (
                  <button
                    type="button"
                    className="memory-icon-btn memory-icon-btn--danger"
                    onClick={() => {
                      setConfirmClearAll(false);
                      setActionError(null);
                      setConfirmDeleteId(item.id);
                    }}
                    disabled={isDeleting || isClearingMemory}
                    aria-label={`Delete note: ${item.fact_text}`}
                    title="Delete note"
                  >
                    <Trash2 size={13} aria-hidden="true" />
                    <span>Delete</span>
                  </button>
                )}
              </div>
            )}
            {isConfirmingDelete && (
              <div className="memory-confirm-row" role="region" aria-label="Confirm note deletion">
                <span>Remove this note?</span>
                <div style={{ display: 'flex', gap: '0.35rem' }}>
                  <button
                    type="button"
                    className="btn btn--secondary memory-mini-btn"
                    onClick={() => setConfirmDeleteId(null)}
                    disabled={isDeleting}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="btn btn--primary memory-mini-btn memory-mini-btn--danger"
                    onClick={() => handleConfirmDelete(item.id)}
                    disabled={isDeleting}
                  >
                    {isDeleting ? 'Removing...' : 'Confirm'}
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </li>
    );
  };

  return (
    <div
      className="memory-drawer-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose?.();
        }
      }}
    >
      <aside
        className="memory-drawer-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="remembered-notes-title"
      >
        <div className="memory-drawer-header">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
              <BookmarkCheck size={17} color="#384632" aria-hidden="true" />
              <h3 id="remembered-notes-title" className="memory-drawer-title">
                Remembered Notes
              </h3>
            </div>
            <p className="memory-drawer-subtitle">
              What {characterName} keeps in mind ({totalCount} {totalCount === 1 ? 'note' : 'notes'})
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            className="modal-close-btn"
            onClick={() => onClose?.()}
            aria-label="Close Remembered Notes"
          >
            <X size={18} />
          </button>
        </div>

        <div className="memory-drawer-body">
          {(memoryError || actionError) && (
            <div className="memory-banner-error" role="alert">
              <AlertCircle size={15} aria-hidden="true" style={{ flexShrink: 0 }} />
              <span>{actionError || memoryError}</span>
            </div>
          )}

          {isLoading && totalCount === 0 ? (
            <div className="memory-empty-state" role="status">
              <div className="btn__spinner" style={{ width: 20, height: 20, borderTopColor: '#384632' }} />
              <span>Loading remembered notes...</span>
            </div>
          ) : totalCount === 0 ? (
            <div className="memory-empty-state">
              <Sparkles size={20} color="#627052" aria-hidden="true" />
              <strong>No remembered notes yet</strong>
              <p>
                As you chat with {characterName}, helpful preferences, goals, and temporary study or daily notes appear here. Private contact or sensitive details are never saved.
              </p>
            </div>
          ) : (
            <>
              <section aria-labelledby="memory-section-long-term" className="memory-section">
                <div className="memory-section-header">
                  <h4 id="memory-section-long-term" className="memory-section-title">
                    Long-Term Memories
                  </h4>
                  <span className="memory-section-count">{longTerm.length}</span>
                </div>
                {longTerm.length > 0 ? (
                  <ul className="memory-notes-list">
                    {longTerm.map((item) => renderMemoryCard(item, false))}
                  </ul>
                ) : (
                  <p className="memory-section-empty">No long-term preferences saved yet.</p>
                )}
              </section>

              <section aria-labelledby="memory-section-short-term" className="memory-section">
                <div className="memory-section-header">
                  <h4 id="memory-section-short-term" className="memory-section-title">
                    Active Temporary Context
                  </h4>
                  <span className="memory-section-count">{shortTerm.length}</span>
                </div>
                {shortTerm.length > 0 ? (
                  <ul className="memory-notes-list">
                    {shortTerm.map((item) => renderMemoryCard(item, true))}
                  </ul>
                ) : (
                  <p className="memory-section-empty">No temporary reminders or exams active right now.</p>
                )}
              </section>
            </>
          )}
        </div>

        {typeof onClearAllMemory === 'function' && (totalCount > 0 || messagesCount > 0) && (
          <div className="memory-drawer-footer">
            {!confirmClearAll ? (
              <button
                type="button"
                className="btn btn--secondary memory-clear-all-btn"
                onClick={() => {
                  setActionError(null);
                  setConfirmDeleteId(null);
                  setConfirmClearAll(true);
                }}
                disabled={isClearingMemory}
              >
                <Trash2 size={14} aria-hidden="true" />
                <span>{isClearingMemory ? 'Clearing...' : 'Clear All Memories'}</span>
              </button>
            ) : (
              <div className="memory-clear-confirm-box" role="region" aria-label="Confirm clearing all companion memory">
                <p>
                  Clear all remembered notes and saved conversation history for <strong>{characterName}</strong>? This action cannot be undone.
                </p>
                <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '0.5rem' }}>
                  <button
                    type="button"
                    className="btn btn--secondary memory-mini-btn"
                    onClick={() => setConfirmClearAll(false)}
                    disabled={isClearingMemory}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="btn btn--primary memory-mini-btn memory-mini-btn--danger"
                    onClick={handleConfirmClearAll}
                    disabled={isClearingMemory}
                  >
                    {isClearingMemory ? 'Clearing...' : 'Yes, Clear All'}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </aside>
    </div>
  );
}
