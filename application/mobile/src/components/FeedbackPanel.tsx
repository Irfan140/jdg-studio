import { useState } from 'react'
import { Pressable, StyleSheet, View } from 'react-native'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Star } from 'lucide-react-native'
import { feedbackLimit, ratingLabels, type Design, type Feedback } from '@shared/studio'
import { designs } from '@/services/designs'
import { useTheme } from '@/theme'
import { Field } from './Field'
import { Button, Copy, layout } from './ui'

export function FeedbackPanel({ design }: { design: Design }) {
  const t = useTheme()
  const cache = useQueryClient()
  const [draft, setDraft] = useState<Feedback | null>(null)
  const rating = draft?.rating ?? design.rating ?? 0
  const comment = draft?.comment ?? design.feedbackComment ?? ''
  const save = useMutation({
    mutationFn: (input: Feedback | null) => designs.feedback(design.id, input),
    onSuccess: (fields) => {
      cache.setQueryData<Design>(['design', design.id], (old) => old && { ...old, ...fields })
      setDraft(null)
    },
  })
  return (
    <View style={s.panel}>
      <Copy variant="label">
        {design.mode === 'mock' ? 'Rate this mock preview' : 'Rate this design'}
      </Copy>
      <View style={s.stars}>
        {ratingLabels.map((label, index) => (
          <Pressable
            key={label}
            accessibilityRole="button"
            accessibilityLabel={index + 1 + ' of 5, ' + label}
            accessibilityState={{ selected: rating === index + 1 }}
            style={s.star}
            disabled={save.isPending}
            onPress={() => setDraft({ rating: index + 1, comment })}
          >
            <Star size={23} color={t.gold} fill={index < rating ? t.gold : 'none'} />
          </Pressable>
        ))}
        {rating > 0 && <Copy variant="meta">{ratingLabels[rating - 1]}</Copy>}
      </View>
      {draft ? (
        <View style={layout.stack}>
          <Field
            label="Comment (optional)"
            multiline
            maxLength={feedbackLimit}
            placeholder="What worked or what was missing?"
            editable={!save.isPending}
            value={comment}
            onChangeText={(text) => setDraft({ rating, comment: text })}
          />
          <Button
            disabled={save.isPending}
            title={save.isPending ? 'Saving…' : 'Save feedback'}
            onPress={() => save.mutate({ rating, comment })}
          />
          <Button
            kind="link"
            disabled={save.isPending}
            title="Cancel"
            onPress={() => {
              setDraft(null)
              save.reset()
            }}
          />
        </View>
      ) : design.rating ? (
        <>
          {!!comment && <Copy>{comment}</Copy>}
          <Button
            kind="outline"
            title="Edit feedback"
            disabled={save.isPending}
            onPress={() => setDraft({ rating, comment })}
          />
          <Button
            kind="link"
            title="Remove feedback"
            disabled={save.isPending}
            onPress={() => save.mutate(null)}
          />
        </>
      ) : null}
      {save.isError && (
        <Copy variant="error" accessibilityRole="alert">
          Couldn’t update feedback. Please try again.
        </Copy>
      )}
      {save.isSuccess && !draft && (
        <Copy variant="meta" accessibilityLiveRegion="polite">
          {save.data.rating ? 'Feedback saved' : 'Feedback removed'}
        </Copy>
      )}
    </View>
  )
}
const s = StyleSheet.create({
  panel: { gap: 8 },
  stars: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap' },
  star: { width: 44, height: 44, alignItems: 'center', justifyContent: 'center' },
})
