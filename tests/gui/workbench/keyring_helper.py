"""In-memory credential store for workbench tests."""


class MemoryKeyring:
    def __init__(self):
        self.entries = {}

    def get_password(self, service, account):
        return self.entries.get((service, account))

    def set_password(self, service, account, password):
        self.entries[service, account] = password

    def delete_password(self, service, account):
        del self.entries[service, account]
