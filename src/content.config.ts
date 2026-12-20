import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const articles = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/articles' }),
  schema: z.object({
    title: z.string(),
    description: z.string().max(160, 'Keep meta descriptions close to ~155 characters.'),
    pubDate: z.coerce.date(),
    updatedDate: z.coerce.date().optional(),
    ogImage: z.string(),
    ogImageAlt: z.string(),
    tags: z.array(z.enum(['ai-governance', 'enterprise-transformation', 'delivery', 'leadership', 'personal-essay'])).optional(),
    // One primary category per article. Drives the /articles filters and related
    // reading. `tags` stays for finer grouping and is not used for filtering.
    category: z.enum(['leadership', 'ai-technology', 'hiring-careers', 'life-society']),
    // Position in the /articles "Author's picks" row (1 to 3). Absent means not featured.
    // Zod validates one entry at a time, so it cannot enforce uniqueness across
    // articles; the index page must guard against duplicate positions.
    featured: z.number().int().min(1).max(3).optional(),
    // Optional manual override for the related-reading block: up to 3 picks,
    // shown in this order. Each pick is a slug, or { slug, note } where `note` is
    // one short line on why to read it next, shown under the title. Every slug
    // must be a published article other than this one, or the build fails
    // (see getRelatedArticles in src/lib/articles.ts).
    related: z
      .array(
        z.union([
          z.string(),
          z.object({
            slug: z.string(),
            note: z.string().max(140, 'Keep related-reading notes to one short line.').optional(),
          }),
        ])
      )
      .max(3)
      .optional(),
    draft: z.boolean().default(true),
    canonical: z.string().url().optional(),
  }),
});

const artifacts = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/artifacts' }),
  schema: z
    .object({
      title: z.string(),
      description: z.string().max(160),
      ogImage: z.string(),
      ogImageAlt: z.string(),
      draft: z.boolean().default(true),
      lastReviewed: z.coerce.date(),
      version: z.string().default('1.0'),
      artifactType: z.enum(['risk-assessment', 'policy', 'checklist']).optional(),
      frameworkAlignment: z
        .array(z.enum(['nist-ai-rmf', 'iso-42001', 'eu-ai-act']))
        .optional(),
      anchorScenario: z.enum(['leadership-agent', 'helios']).optional(),
      order: z.number().int().optional(),
      downloadPath: z.string().optional(),
      downloadFormat: z.enum(['pdf', 'docx', 'xlsx']).optional(),
      canonical: z.string().url().optional(),
    })
    .refine(
      (d) => (d.downloadPath === undefined) === (d.downloadFormat === undefined),
      { message: 'downloadPath and downloadFormat must be set together' }
    )
    .refine((d) => d.lastReviewed <= new Date(), {
      message: 'lastReviewed cannot be in the future',
    }),
});

// Evidence library: one entry per body of work the site makes claims about.
// Labels use the same governance model as the portfolio assistant
// (verified / illustrative / in-development), and every entry names the
// knowledge-file record it comes from in `corpusKeys`, so the page and the
// assistant can never disagree about what a piece of work is.
const evidence = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/evidence' }),
  schema: z.object({
    title: z.string(),
    subtitle: z.string().optional(),
    summary: z.string().max(280),
    status: z.enum(['verified', 'illustrative', 'in-development']),
    kind: z.enum(['program-delivery', 'built-system', 'scenario', 'design']),
    period: z.string().optional(),
    corpusKeys: z.array(z.string()).min(1),
    claims: z.array(z.string()).default([]),
    links: z
      .array(
        z.object({
          label: z.string(),
          href: z.string(),
          kind: z.enum(['pdf', 'artifact', 'section', 'code', 'resume']),
        })
      )
      .default([]),
    questions: z.array(z.string()).max(3).default([]),
    order: z.number().int(),
    draft: z.boolean().default(true),
  }),
});

export const collections = { articles, artifacts, evidence };
