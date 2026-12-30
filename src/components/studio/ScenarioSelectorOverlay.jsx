import React from 'react';
import { Check, X } from 'lucide-react';
import { CINEMATIC_SCENARIOS, normalizeScenarioId } from '../../utils/cinematicScenarios';
import { ScenarioBackdropArtwork } from './CinematicScenarioStage';

/**
 * Five-card scenario selector overlay for ASTERIA's Cinematic Two-Character Mode.
 * Displays each scene's distinct SVG artwork thumbnail, title, and conversation mood.
 * Switching scenarios updates only the visual environment without touching identity or memory.
 */
export default function ScenarioSelectorOverlay({
  isOpen = false,
  selectedScenarioId = 'sunset_park_bench',
  onSelectScenario,
  onClose
}) {
  if (!isOpen) return null;
  const activeId = normalizeScenarioId(selectedScenarioId);

  return (
    <section
      className="cinema-scenario-popover"
      role="dialog"
      aria-label="Choose conversation scenario"
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem' }}>
        <div>
          <strong style={{ fontSize: '0.88rem', color: '#F8F9F5' }}>Choose Anime Environment</strong>
          <div style={{ fontSize: '0.72rem', color: 'rgba(240, 244, 236, 0.78)', marginTop: '0.1rem' }}>
            Switch scenes anytime — your friend, voice, and remembered notes stay connected.
          </div>
        </div>
        {onClose && (
          <button
            type="button"
            className="cinema-pill"
            onClick={onClose}
            aria-label="Close scenario selector"
            style={{ padding: '0.32rem' }}
          >
            <X size={15} aria-hidden="true" />
          </button>
        )}
      </div>

      <div className="cinema-scenario-grid" role="listbox" aria-label="Five conversation scenarios">
        {CINEMATIC_SCENARIOS.map((sc) => {
          const isSelected = sc.id === activeId;
          return (
            <button
              key={sc.id}
              type="button"
              role="option"
              aria-selected={isSelected}
              className={`cinema-scenario-card ${isSelected ? 'cinema-scenario-card--selected' : ''}`}
              onClick={() => onSelectScenario?.(sc.id)}
            >
              <div className="cinema-scenario-card__thumb">
                <ScenarioBackdropArtwork scenarioId={sc.id} thumbnail={true} />
                {isSelected && (
                  <span
                    style={{
                      position: 'absolute',
                      top: 6,
                      right: 6,
                      width: 20,
                      height: 20,
                      borderRadius: '50%',
                      background: '#67A34E',
                      color: '#FFFFFF',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      boxShadow: '0 2px 6px rgba(0,0,0,0.35)'
                    }}
                  >
                    <Check size={12} aria-hidden="true" />
                  </span>
                )}
              </div>
              <div className="cinema-scenario-card__info">
                <div className="cinema-scenario-card__title">{sc.title}</div>
                <div className="cinema-scenario-card__desc">{sc.description}</div>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
