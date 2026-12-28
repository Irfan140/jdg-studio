import type { PrismaClient } from '../generated/prisma/client'
import type { DashboardQuery } from '../schemas/admin.schema'

export function adminRepository(db: PrismaClient) {
  return {
    async access(id: string) {
      const user = await db.user.findUnique({ where: { id }, select: { role: true } })
      return user?.role === 'ADMIN'
    },
    async stats(
      { mode, low, page }: DashboardQuery,
      today: Date,
      since: Date | undefined,
      size: number,
    ) {
      const where = { mode, rating: { not: null }, feedbackAt: { gte: since } }
      const distribution = db.design.groupBy({ by: ['rating'], where, _count: true })
      const [users, attempts, designs, creators, raters, ratings, reviews] = await db.$transaction([
        db.user.count(),
        db.liveUsage.findUnique({ where: { day: today }, select: { attempts: true } }),
        db.design.count({ where: { mode } }),
        db.user.count({ where: { designs: { some: { mode, createdAt: { gte: today } } } } }),
        db.user.count({ where: { designs: { some: where } } }),
        distribution,
        db.design.findMany({
          where: low === 'true' ? { ...where, rating: { lte: 2 } } : where,
          select: { rating: true, feedbackComment: true, feedbackAt: true, adapter: true },
          orderBy: [{ feedbackAt: 'desc' }, { id: 'desc' }],
          take: size + 1,
          skip: (page - 1) * size,
        }),
      ])
      return {
        users,
        attempts: attempts?.attempts ?? 0,
        designs,
        creators,
        raters,
        ratings,
        reviews,
      }
    },
  }
}
