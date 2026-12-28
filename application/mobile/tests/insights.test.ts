import { expect, test } from 'bun:test'
import appConfig from '../app.config'

test('Insights and Updates use the same EAS project', () => {
  const config = appConfig()
  const id = config.extra?.eas?.projectId
  expect(id).toBeTruthy()
  expect(config.updates?.url).toBe('https://u.expo.dev/' + id)
})

test('Insights is installed for both native platforms', async () => {
  const module = await Bun.file(
    import.meta.dir + '/../node_modules/expo-insights/expo-module.config.json',
  ).json()
  expect(module.platforms).toContain('android')
  expect(module.platforms).toContain('apple')
})
