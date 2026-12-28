import { z } from 'zod'

export const dashboardSchema = z
  .object({
    mode: z.enum(['live', 'mock']).default('live'),
    days: z.enum(['7', '30', 'all']).default('30'),
    low: z.enum(['true', 'false']).default('false'),
    page: z.coerce.number().int().min(1).max(100000).default(1),
  })
  .strict()
export type DashboardQuery = z.infer<typeof dashboardSchema>
