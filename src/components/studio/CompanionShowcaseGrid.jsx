import React from 'react';
import { Plus } from 'lucide-react';

export const DEFAULT_SHOWCASE_TEMPLATES = [
  {
    template_id: 'male_friend',
    label: 'Male Friend',
    category: 'anime',
    image_url: '/companions/male_friend.png',
    default_personality: 'Friendly, funny, and supportive.'
  },
  {
    template_id: 'female_friend',
    label: 'Female Friend',
    category: 'anime',
    image_url: '/companions/female_friend.png',
    default_personality: 'Caring, cheerful, and empathetic.'
  },
  {
    template_id: 'kid_friend',
    label: 'Kid Friend',
    category: 'chibi',
    image_url: '/companions/kid_friend.png',
    default_personality: 'Playful, curious, and energetic.'
  },
  {
    template_id: 'dog_friend',
    label: 'Dog Friend',
    category: 'pet',
    image_url: '/companions/dog_friend.png',
    default_personality: 'Loyal, excited, and lovable.'
  },
  {
    template_id: 'cat_friend',
    label: 'Cat Friend',
    category: 'pet',
    image_url: '/companions/cat_friend.png',
    default_personality: 'Calm, clever, and mischievous.'
  }
];

const CATEGORY_BADGES = {
  anime: 'Anime Friend',
  chibi: 'Chibi Friend',
  pet: 'Virtual Pet'
};

/**
 * Displays the five canonical ASTERIA companion templates with distinct CSS entrance
 * animations and gentle post-intro idle motion, cleanly separated from user-created records.
 */
const CompanionShowcaseGrid = React.memo(function CompanionShowcaseGrid({
  templates = DEFAULT_SHOWCASE_TEMPLATES,
  onSelectTemplate
}) {
  const items = Array.isArray(templates) && templates.length === 5 ? templates : DEFAULT_SHOWCASE_TEMPLATES;

  return (
    <section className="showcase-section" aria-labelledby="showcase-heading">
      <div className="dash-header-row showcase-section__header">
        <div>
          <span className="showcase-eyebrow">Starter Companion Templates</span>
          <h2 id="showcase-heading" className="font-serif showcase-heading">
            Meet ASTERIA&apos;s Five Anime Friends
          </h2>
          <p className="showcase-subheading">
            Preview each companion below, then choose one to personalize with your own name.
          </p>
        </div>
      </div>

      <div className="showcase-grid" role="list" aria-label="Five predefined companion templates">
        {items.map((tpl) => {
          const tplId = tpl.template_id;
          const badge = CATEGORY_BADGES[String(tpl.category || '').toLowerCase()] || 'Template';
          return (
            <article
              key={tplId}
              role="listitem"
              className="showcase-card"
              data-template-id={tplId}
            >
              <div className="showcase-card__top">
                <span className="showcase-template-pill">{badge}</span>
              </div>

              <div className="showcase-art-stage">
                <div className={`showcase-intro showcase-intro--${tplId}`}>
                  <div className={`showcase-idle showcase-idle--${tplId}`}>
                    <img
                      src={tpl.image_url}
                      alt={`${tpl.label} template`}
                      className="showcase-art-img"
                      loading="eager"
                      decoding="async"
                    />
                  </div>
                </div>
              </div>

              <div className="showcase-card__body">
                <h3 className="showcase-card__title">{tpl.label}</h3>
                <p className="showcase-card__personality">{tpl.default_personality}</p>
              </div>

              <button
                type="button"
                className="btn btn--secondary showcase-choose-btn"
                onClick={() => onSelectTemplate?.(tplId)}
              >
                <Plus size={14} aria-hidden="true" />
                <span>Choose {tpl.label}</span>
              </button>
            </article>
          );
        })}
      </div>
    </section>
  );
});

export default CompanionShowcaseGrid;
