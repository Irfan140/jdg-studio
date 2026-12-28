import { ApiError } from '../lib/error'
import type { adminRepository } from '../repositories/admin.repository'
import type { DashboardQuery } from '../schemas/admin.schema'

export function adminService(repo: ReturnType<typeof adminRepository>, dailyLimit: number) {
  return {
    access: repo.access,
    async dashboard(id: string, query: DashboardQuery) {
      if (!(await repo.access(id))) throw new ApiError(403, 'ADMIN_REQUIRED')
      const today = new Date()
      today.setUTCHours(0, 0, 0, 0)
      const since =
        query.days === 'all'
          ? undefined
          : new Date(today.getTime() - (Number(query.days) - 1) * 86400000)
      const size = 10
      const { ratings, reviews, ...stats } = await repo.stats(query, today, since, size)
      const counts = [1, 2, 3, 4, 5].map(
        (n) => ratings.find((row) => row.rating === n)?._count ?? 0,
      )
      const total = counts.reduce((a, b) => a + b, 0)
      const average = total
        ? counts.reduce((sum, count, i) => sum + count * (i + 1), 0) / total
        : null
      return {
        ...stats,
        dailyLimit,
        counts,
        total,
        average,
        reviews: reviews.slice(0, size),
        hasMore: reviews.length > size,
      }
    },
  }
}
export type AdminService = ReturnType<typeof adminService>
