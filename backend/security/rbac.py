from backend.models.user import User


def get_user_roles(user: User) -> set[str]:
    return {role.name for role in user.roles}


def get_user_permissions(user: User) -> set[str]:
    permissions: set[str] = set()
    for role in user.roles:
        permissions.update(permission.name for permission in role.permissions)
    return permissions


def user_has_permission(user: User, permission: str) -> bool:
    return permission in get_user_permissions(user)
