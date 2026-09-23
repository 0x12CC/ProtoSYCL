#pragma once

#include "group.hpp"
#include "memory_scope.hpp"
#include "sub_group.hpp"

#include <cstring>
#include <type_traits>

namespace sycl {

template <class T> struct is_group : std::false_type {};

template <class T> inline constexpr bool is_group_v = is_group<T>::value;

template <int Dimensions>
struct is_group<group<Dimensions>> : std::true_type {};

template <> struct is_group<sub_group> : std::true_type {};

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
void group_barrier(Group g, memory_scope scope = Group::fence_scope);

template <typename Group, typename T>
  requires(is_group_v<std::decay_t<Group>> && std::is_trivially_copyable_v<T>)
T group_broadcast(Group g, T x, typename Group::linear_id_type local_linear_id);

template <typename Group, typename T>
  requires(is_group_v<std::decay_t<Group>> && std::is_trivially_copyable_v<T>)
T group_broadcast(Group g, T x) {
  return sycl::group_broadcast(g, x, 0);
}

template <typename Group, typename T>
  requires(is_group_v<std::decay_t<Group>> && std::is_trivially_copyable_v<T>)
T group_broadcast(Group g, T x,
                  typename Group::linear_id_type local_linear_id) {
  sycl::group_barrier(g);
  if (g.get_local_linear_id() == local_linear_id) {
    auto &dst_scratch = (*detail::get_scratch(g))[local_linear_id];
    dst_scratch.resize(sizeof(x));
    std::memcpy(dst_scratch.data(), &x, sizeof(x));
  }

  sycl::group_barrier(g);
  const auto &src_scratch = (*detail::get_scratch(g))[local_linear_id];
  std::memcpy(&x, src_scratch.data(), sizeof(x));
  return x;
}

template <typename Group, typename T>
  requires(is_group_v<std::decay_t<Group>> && std::is_trivially_copyable_v<T>)
T group_broadcast(Group g, T x, typename Group::id_type local_id) {
  const auto local_linear_id = detail::linearize(local_id, g.get_local_range());
  return group_broadcast(g, x, local_linear_id);
}

template <typename Group>
  requires(is_group_v<std::decay_t<Group>>)
void group_barrier(Group g, memory_scope scope) {
  (void)scope;
  std::barrier<> *barrier = detail::get_barrier(g);
  barrier->arrive_and_wait();
}

} // namespace sycl
